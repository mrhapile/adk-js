/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type {Bucket, File, Storage} from '@google-cloud/storage';

/** What the client passes to a request interceptor, and expects back. */
type RequestOptions = ReturnType<File['interceptors'][number]['request']>;

// Matches google-cloud-storage's multipart ceiling: larger payloads use a
// resumable upload.
const MAX_MULTIPART_BYTES = 8 * 1024 * 1024;

function field(value: unknown, key: string): unknown {
  return typeof value === 'object' && value !== null
    ? Reflect.get(value, key)
    : undefined;
}

/**
 * Whether an upload failed only because its object already exists. Cloud
 * Storage also answers 412 when an organization policy blocks the write, and
 * then nothing is stored, so the reason has to match too.
 */
function isAlreadyStored(error: unknown): boolean {
  // A multipart upload rejects with the client's ApiError, a resumable one with
  // the HTTP error and the API error in its response body.
  const apiError =
    field(field(field(error, 'response'), 'data'), 'error') ?? error;
  const errors = field(apiError, 'errors');
  return (
    Number(field(apiError, 'code')) === 412 &&
    Array.isArray(errors) &&
    errors.some((item) => field(item, 'reason') === 'conditionNotMet')
  );
}

/**
 * Uploads large or binary content to GCS so rows can reference it instead of
 * inlining it.
 */
export class GcsOffloader {
  private readonly bucket: Bucket;

  constructor({bucketName, storage}: {bucketName: string; storage: Storage}) {
    this.bucket = storage.bucket(bucketName);
  }

  async uploadContent({
    data,
    contentType,
    path,
    timeoutMs,
  }: {
    data: Buffer | string;
    contentType: string;
    path: string;
    /** Milliseconds after which the client aborts an unanswered request. */
    timeoutMs?: number;
  }): Promise<string> {
    const file = this.bucket.file(path);
    if (timeoutMs !== undefined) {
      // The client ignores the `timeout` option of `save()`. An interceptor
      // reaches both multipart and resumable requests.
      file.interceptors.push({
        request: (options: RequestOptions) => ({
          ...options,
          timeout: timeoutMs,
        }),
      });
    }
    // Create-only, which also lets the client retry. `path` holds a UUID made
    // for this upload, so an object already there is this one: an earlier
    // attempt stored it and its response was lost.
    try {
      await file.save(data, {
        contentType,
        resumable: Buffer.byteLength(data) > MAX_MULTIPART_BYTES,
        preconditionOpts: {ifGenerationMatch: 0},
      });
    } catch (error) {
      if (!isAlreadyStored(error)) {
        throw error;
      }
    }
    return `gs://${this.bucket.name}/${path}`;
  }
}
