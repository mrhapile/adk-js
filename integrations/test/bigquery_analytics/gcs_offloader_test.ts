/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {Storage} from '@google-cloud/storage';
import {logger} from '@google/adk';
import {createServer, type RequestListener, type Server} from 'node:http';
import {type AddressInfo} from 'node:net';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import {HybridContentParser} from '../../src/bigquery_analytics/content_parser.js';
import {GcsOffloader} from '../../src/bigquery_analytics/gcs_offloader.js';

/** Past the multipart limit, so the client uses a resumable upload. */
const RESUMABLE_BYTES = 8 * 1024 * 1024 + 1;

const servers: Server[] = [];

afterEach(async () => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  await Promise.all(
    servers.splice(0).map((server) => {
      server.closeAllConnections();
      return new Promise((resolve) => server.close(resolve));
    }),
  );
});

/** An offloader whose real Cloud Storage client talks to a local server. */
async function offloaderFor(listener: RequestListener): Promise<GcsOffloader> {
  const server = createServer(listener);
  servers.push(server);
  await new Promise<void>((resolve) =>
    server.listen(0, '127.0.0.1', () => resolve()),
  );
  const {port} = server.address() as AddressInfo;
  return new GcsOffloader({
    bucketName: 'bucket',
    storage: new Storage({
      projectId: 'p',
      apiEndpoint: `http://127.0.0.1:${port}`,
      useAuthWithCustomEndpoint: false,
    }),
  });
}

function preconditionFailed(reason: string): RequestListener {
  return (request, response) => {
    request.resume().on('end', () => {
      response.writeHead(412, {
        'content-type': 'application/json; charset=UTF-8',
      });
      response.end(
        JSON.stringify({
          error: {code: 412, message: reason, errors: [{reason}]},
        }),
      );
    });
  };
}

function upload(offloader: GcsOffloader, bytes: number, timeoutMs = 5000) {
  return offloader.uploadContent({
    data: Buffer.alloc(bytes),
    contentType: 'text/plain',
    path: 'a/b.txt',
    timeoutMs,
  });
}

describe('GcsOffloader against a local server', () => {
  it('succeeds when a retry finds the object the lost response stored', async () => {
    let requests = 0;
    const offloader = await offloaderFor((request, response) => {
      requests += 1;
      if (requests > 1) {
        preconditionFailed('conditionNotMet')(request, response);
        return;
      }
      request.resume().on('end', () => request.socket.destroy());
    });

    await expect(upload(offloader, 10)).resolves.toBe('gs://bucket/a/b.txt');
    expect(requests).toBe(2);
  });

  it.each([
    ['multipart', 10],
    ['resumable', RESUMABLE_BYTES],
  ])('tells a stored object from a blocked %s upload', async (_kind, bytes) => {
    const stored = await offloaderFor(preconditionFailed('conditionNotMet'));
    await expect(upload(stored, bytes)).resolves.toBe('gs://bucket/a/b.txt');

    const blocked = await offloaderFor(
      preconditionFailed('orgPolicyConstraintFailed'),
    );
    await expect(upload(blocked, bytes)).rejects.toThrow();
  });

  it.each([
    ['multipart', 10],
    ['resumable', RESUMABLE_BYTES],
  ])('aborts a %s request that gets no answer', async (_kind, bytes) => {
    let onClosed: () => void;
    const closed = new Promise<void>((resolve) => (onClosed = resolve));
    const offloader = await offloaderFor((request, response) => {
      request.on('error', () => undefined).resume();
      response.on('close', () => onClosed());
    });

    await expect(upload(offloader, bytes, 100)).rejects.toThrow(
      'network timeout',
    );
    await closed;
  });
});

class StubOffloader extends GcsOffloader {
  readonly paths: string[] = [];

  constructor(private readonly respond: (path: string) => Promise<string>) {
    super({bucketName: 'bucket', storage: new Storage({projectId: 'p'})});
  }

  override uploadContent({path}: {path: string}): Promise<string> {
    this.paths.push(path);
    return this.respond(path);
  }
}

function parserWith(offloader: GcsOffloader, uploadTimeoutMs?: number) {
  return new HybridContentParser({
    offloader,
    traceId: 't',
    spanId: 's',
    maxLength: 100,
    uploadTimeoutMs,
  });
}

function images(count: number) {
  return {
    parts: Array.from({length: count}, () => ({
      inlineData: {data: 'eA==', mimeType: 'image/png'},
    })),
  };
}

describe('HybridContentParser uploads', () => {
  beforeEach(() => {
    vi.spyOn(logger, 'warn').mockImplementation(() => undefined);
  });

  it('fails queued uploads with the stalled ones and then recovers', async () => {
    let stalled = true;
    const offloader = new StubOffloader((path) =>
      stalled
        ? new Promise(() => undefined)
        : Promise.resolve(`gs://b/${path}`),
    );
    vi.useFakeTimers();
    const parser = parserWith(offloader, 1000);

    const parsing = parser.parse(images(20), {kind: 'content'});
    await vi.advanceTimersByTimeAsync(1000);
    const {parts} = await parsing;

    expect(parts.map((part) => part.text)).toEqual(
      Array.from({length: 20}, () => '[UPLOAD FAILED]'),
    );
    // The 12 that were waiting for a slot never started.
    expect(offloader.paths).toHaveLength(8);

    stalled = false;
    const next = await parser.parse(images(20), {kind: 'content'});
    expect(
      next.parts.every((part) => part.storage_mode === 'GCS_REFERENCE'),
    ).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('keeps text inline when its upload times out', async () => {
    vi.useFakeTimers();
    const parser = parserWith(
      new StubOffloader(() => new Promise(() => undefined)),
      1000,
    );

    const parsing = parser.parse(
      {parts: [{text: 'x'.repeat(200)}]},
      {kind: 'content'},
    );
    await vi.advanceTimersByTimeAsync(1000);
    const {payload, parts, isTruncated} = await parsing;

    const kept = `${'x'.repeat(100)}...[TRUNCATED]`;
    expect(payload).toEqual({text_summary: kept});
    expect(parts[0]).toMatchObject({storage_mode: 'INLINE', text: kept});
    expect(isTruncated).toBe(true);
  });

  it('names the folder by UTC date', async () => {
    vi.useFakeTimers({now: new Date('2027-01-02T12:00:00.000Z')});
    // Stands in for a host whose local date differs from the UTC one.
    vi.spyOn(Date.prototype, 'getDate').mockReturnValue(3);
    const offloader = new StubOffloader(async (path) => `gs://b/${path}`);

    await parserWith(offloader).parse(images(1), {kind: 'content'});

    expect(offloader.paths[0]).toMatch(/^2027-01-02\/t\/s_/);
  });
});
