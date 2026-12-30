/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BaseLlm,
  BaseLlmConnection,
  Context,
  Event,
  getFunctionCalls,
  getFunctionResponses,
  InMemoryRunner,
  LlmAgent,
  LlmRequest,
  LlmResponse,
  LoadMcpResourceTool,
  McpRequireConfirmation,
  McpToolset,
  MCPToolset,
  REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
  RunAsyncToolRequest,
} from '@google/adk';
import {Content, createUserContent, Type} from '@google/genai';
import {beforeEach, describe, expect, it, Mock, vi} from 'vitest';

/**
 * Builds a {@link LoadMcpResourceTool} backed by a minimal mock toolset. Only
 * `listResources`/`readResource` are exercised by the tool, so those are the
 * only methods stubbed.
 */
function setup() {
  const listResources = vi.fn().mockResolvedValue([] as string[]);
  const readResource = vi.fn().mockResolvedValue([]);
  const toolset = {listResources, readResource} as unknown as MCPToolset;
  const tool = new LoadMcpResourceTool(toolset);
  return {tool, listResources, readResource};
}

/** A throwaway tool context; the tool never reads from it. */
const toolContext = {} as unknown as Context;

/** Builds a bare LlmRequest suitable for `processLlmRequest`. */
function makeLlmRequest(contents: Content[] = []): LlmRequest {
  return {contents, toolsDict: {}, liveConnectConfig: {}};
}

/** Builds a content whose first part is a `load_mcp_resource` function response. */
function functionResponseContent(response: Record<string, unknown>): Content {
  return {
    role: 'user',
    parts: [{functionResponse: {name: 'load_mcp_resource', response}}],
  };
}

describe('LoadMcpResourceTool', () => {
  let listResources: Mock;
  let readResource: Mock;
  let tool: LoadMcpResourceTool;

  beforeEach(() => {
    ({tool, listResources, readResource} = setup());
  });

  it('initializes with the load_mcp_resource name', () => {
    expect(tool.name).toBe('load_mcp_resource');
  });

  describe('_getDeclaration', () => {
    it('declares a resource_names array-of-strings parameter', () => {
      const declaration = tool._getDeclaration();

      expect(declaration.name).toBe('load_mcp_resource');
      const resourceNames =
        declaration.parameters?.properties?.['resource_names'];
      expect(resourceNames?.type).toBe(Type.ARRAY);
      expect(resourceNames?.items?.type).toBe(Type.STRING);
    });
  });

  describe('runAsync', () => {
    it('echoes the requested resource names with a status', async () => {
      const result = (await tool.runAsync({
        args: {resource_names: ['res1', 'res2']},
        toolContext,
      })) as {resource_names: string[]; status: string};

      expect(result.resource_names).toEqual(['res1', 'res2']);
      expect(result.status).toContain('temporarily inserted');
    });

    it('defaults resource_names to an empty array when absent', async () => {
      const result = (await tool.runAsync({
        args: {},
        toolContext,
      } as RunAsyncToolRequest)) as {resource_names: string[]};

      expect(result.resource_names).toEqual([]);
    });
  });

  describe('processLlmRequest', () => {
    it('injects the resource list into the system instruction', async () => {
      listResources.mockResolvedValue(['res1', 'res2']);
      const llmRequest = makeLlmRequest([]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.config?.systemInstruction).toContain('res1');
      expect(llmRequest.config?.systemInstruction).toContain('res2');
    });

    it('does not inject instructions when there are no resources', async () => {
      listResources.mockResolvedValue([]);
      const llmRequest = makeLlmRequest([]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.config?.systemInstruction).toBeUndefined();
    });

    it('swallows list errors and still processes function responses', async () => {
      listResources.mockRejectedValue(new Error('list failed'));
      readResource.mockResolvedValue([
        {uri: 'file:///res1', mimeType: 'text/plain', text: 'hello content'},
      ]);
      const llmRequest = makeLlmRequest([
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await expect(
        tool.processLlmRequest({toolContext, llmRequest}),
      ).resolves.toBeUndefined();

      expect(llmRequest.contents).toHaveLength(2);
    });

    it('appends text resource content', async () => {
      readResource.mockResolvedValue([
        {uri: 'file:///res1', mimeType: 'text/plain', text: 'hello content'},
      ]);
      const llmRequest = makeLlmRequest([
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(readResource).toHaveBeenCalledWith('res1');
      expect(llmRequest.contents).toHaveLength(2);
      const appended = llmRequest.contents[1];
      expect(appended.role).toBe('user');
      expect(appended.parts?.[0].text).toBe('Resource res1 is:');
      expect(appended.parts?.[1].text).toBe('hello content');
    });

    it('appends binary resource content without decoding the base64 blob', async () => {
      const blob = Buffer.from('binary data').toString('base64');
      readResource.mockResolvedValue([
        {uri: 'file:///res1', mimeType: 'image/png', blob},
      ]);
      const llmRequest = makeLlmRequest([
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      const part = llmRequest.contents[1].parts?.[1];
      expect(part?.inlineData?.data).toBe(blob);
      expect(part?.inlineData?.mimeType).toBe('image/png');
    });

    it('defaults the mime type for binary content that lacks one', async () => {
      const blob = Buffer.from('binary data').toString('base64');
      readResource.mockResolvedValue([{uri: 'file:///res1', blob}]);
      const llmRequest = makeLlmRequest([
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      const part = llmRequest.contents[1].parts?.[1];
      expect(part?.inlineData?.mimeType).toBe('application/octet-stream');
    });

    it('renders a placeholder for unknown content types', async () => {
      readResource.mockResolvedValue([{uri: 'file:///res1'}]);
      const llmRequest = makeLlmRequest([
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents[1].parts?.[1].text).toContain(
        'Unknown content type',
      );
    });

    it('swallows read errors and appends nothing for that resource', async () => {
      readResource.mockRejectedValue(new Error('read failed'));
      const llmRequest = makeLlmRequest([
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await expect(
        tool.processLlmRequest({toolContext, llmRequest}),
      ).resolves.toBeUndefined();

      expect(llmRequest.contents).toHaveLength(1);
    });

    it('does nothing when the last content is not a matching function response', async () => {
      const llmRequest = makeLlmRequest([
        {
          role: 'user',
          parts: [{functionResponse: {name: 'other_tool', response: {}}}],
        },
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(1);
      expect(readResource).not.toHaveBeenCalled();
    });

    it('does nothing when the last content has no parts', async () => {
      const llmRequest = makeLlmRequest([{role: 'user'}]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(1);
      expect(readResource).not.toHaveBeenCalled();
    });

    it('does nothing when the last content has an empty parts array', async () => {
      const llmRequest = makeLlmRequest([{role: 'user', parts: []}]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(1);
      expect(readResource).not.toHaveBeenCalled();
    });

    it('does nothing when the first part is not a function response', async () => {
      const llmRequest = makeLlmRequest([
        {role: 'user', parts: [{text: 'just text'}]},
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(1);
      expect(readResource).not.toHaveBeenCalled();
    });

    it('reads nothing when the function response omits resource_names', async () => {
      const llmRequest = makeLlmRequest([
        {
          role: 'user',
          parts: [{functionResponse: {name: 'load_mcp_resource'}}],
        },
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(1);
      expect(readResource).not.toHaveBeenCalled();
    });

    it('appends content after a preceding conversation turn', async () => {
      readResource.mockResolvedValue([
        {uri: 'file:///res1', mimeType: 'text/plain', text: 'hello content'},
      ]);
      const llmRequest = makeLlmRequest([
        {role: 'user', parts: [{text: 'earlier message'}]},
        functionResponseContent({resource_names: ['res1']}),
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(3);
      expect(llmRequest.contents[2].parts?.[1].text).toBe('hello content');
    });

    it('loads MCP resources when called in parallel alongside other tools', async () => {
      readResource.mockResolvedValue([
        {uri: 'file:///res1', mimeType: 'text/plain', text: 'parallel content'},
      ]);
      const llmRequest = makeLlmRequest([
        {role: 'user', parts: [{text: 'run tools'}]},
        {
          role: 'model',
          parts: [
            {functionCall: {name: 'other_tool', args: {}}},
            {
              functionCall: {
                name: 'load_mcp_resource',
                args: {resource_names: ['res1']},
              },
            },
          ],
        },
        {
          role: 'user',
          parts: [
            {functionResponse: {name: 'other_tool', response: {status: 'ok'}}},
            {
              functionResponse: {
                name: 'load_mcp_resource',
                response: {resource_names: ['res1']},
              },
            },
          ],
        },
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(4);
      expect(llmRequest.contents[3].parts?.[1].text).toBe('parallel content');
    });

    it('loads MCP resources when called sequentially before other tools in the same turn', async () => {
      readResource.mockResolvedValue([
        {
          uri: 'file:///res1',
          mimeType: 'text/plain',
          text: 'sequential content',
        },
      ]);
      const llmRequest = makeLlmRequest([
        {role: 'user', parts: [{text: 'run tools'}]},
        {
          role: 'model',
          parts: [
            {
              functionCall: {
                name: 'load_mcp_resource',
                args: {resource_names: ['res1']},
              },
            },
          ],
        },
        {
          role: 'user',
          parts: [
            {
              functionResponse: {
                name: 'load_mcp_resource',
                response: {resource_names: ['res1']},
              },
            },
          ],
        },
        {
          role: 'model',
          parts: [{functionCall: {name: 'other_tool', args: {}}}],
        },
        {
          role: 'user',
          parts: [
            {functionResponse: {name: 'other_tool', response: {status: 'ok'}}},
          ],
        },
      ]);

      await tool.processLlmRequest({toolContext, llmRequest});

      expect(llmRequest.contents).toHaveLength(6);
      expect(llmRequest.contents[5].parts?.[1].text).toBe('sequential content');
    });
  });

  describe('requireConfirmation', () => {
    const SECRET = 'secret resource text';

    /** Calls `load_mcp_resource` once, then answers with text. */
    class ScriptedLlm extends BaseLlm {
      readonly requests: string[] = [];

      constructor(private readonly resourceNames: string[]) {
        super({model: 'scripted-llm'});
      }

      async *generateContentAsync(
        request: LlmRequest,
      ): AsyncGenerator<LlmResponse, void> {
        this.requests.push(JSON.stringify(request.contents));
        yield {
          content: {
            role: 'model',
            parts: [
              this.requests.length === 1
                ? {
                    functionCall: {
                      name: 'load_mcp_resource',
                      args: {resource_names: this.resourceNames},
                    },
                  }
                : {text: 'done'},
            ],
          },
        };
      }

      override async connect(): Promise<BaseLlmConnection> {
        throw new Error('Not used by these tests.');
      }
    }

    /** Runs an agent whose real toolset has its two resource calls stubbed. */
    async function startRun(
      requireConfirmation: McpRequireConfirmation | undefined,
      resourceNames = ['private'],
    ) {
      const toolset = new McpToolset({
        connectionParams: {
          type: 'StdioConnectionParams',
          serverParams: {command: 'unused'},
        },
        requireConfirmation,
      });
      vi.spyOn(toolset, 'listResources').mockResolvedValue(['private']);
      const read = vi
        .spyOn(toolset, 'readResource')
        .mockResolvedValue([{uri: 'file:///private', text: SECRET}]);
      const llm = new ScriptedLlm(resourceNames);
      const runner = new InMemoryRunner({
        agent: new LlmAgent({
          name: 'resource_agent',
          model: llm,
          tools: [new LoadMcpResourceTool(toolset)],
        }),
        appName: 'resource_app',
      });
      const session = await runner.sessionService.createSession({
        appName: 'resource_app',
        userId: 'user',
      });
      const send = async (newMessage: Content): Promise<Event[]> => {
        const events: Event[] = [];
        for await (const event of runner.runAsync({
          userId: 'user',
          sessionId: session.id,
          newMessage,
        })) {
          events.push(event);
        }
        return events;
      };
      const events = await send(createUserContent('Read the resource.'));
      const confirmationCall = events
        .flatMap(getFunctionCalls)
        .find((call) => call.name === REQUEST_CONFIRMATION_FUNCTION_CALL_NAME);
      const answer = (confirmed: boolean) =>
        send({
          role: 'user',
          parts: [
            {
              functionResponse: {
                id: confirmationCall?.id,
                name: REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                response: {confirmed},
              },
            },
          ],
        });
      return {llm, read, events, confirmationCall, answer};
    }

    it('pauses without reading the resource, then loads it once approved', async () => {
      const {llm, read, confirmationCall, answer} = await startRun(true);

      expect(confirmationCall?.args?.['originalFunctionCall']).toMatchObject({
        name: 'load_mcp_resource',
        args: {resource_names: ['private']},
      });
      expect(llm.requests).toHaveLength(1);
      expect(read).not.toHaveBeenCalled();

      await answer(true);

      expect(read).toHaveBeenCalledExactlyOnceWith('private');
      expect(llm.requests).toHaveLength(2);
      expect(llm.requests[1]).toContain(SECRET);
    });

    it('never reads the resource when the call is rejected', async () => {
      const {llm, read, answer} = await startRun(true);

      const events = await answer(false);

      expect(
        events.flatMap(getFunctionResponses).map((r) => r.response),
      ).toEqual([{error: 'This tool call is rejected.'}]);
      expect(llm.requests).toHaveLength(2);
      expect(llm.requests[1]).not.toContain(SECRET);
      expect(read).not.toHaveBeenCalled();
    });

    it.each([undefined, false])(
      'loads the resource without asking when the setting is %s',
      async (requireConfirmation) => {
        const {llm, read, confirmationCall} =
          await startRun(requireConfirmation);

        expect(confirmationCall).toBeUndefined();
        expect(read).toHaveBeenCalledExactlyOnceWith('private');
        expect(llm.requests[1]).toContain(SECRET);
      },
    );

    it.each([
      ['private', true],
      ['public', false],
    ])(
      'asks an async predicate about resource_names (%s: %s)',
      async (resourceName, gated) => {
        const predicate = vi.fn<Exclude<McpRequireConfirmation, boolean>>(
          async (args) =>
            (args['resource_names'] as string[]).includes('private'),
        );

        const {read, confirmationCall} = await startRun(predicate, [
          resourceName,
        ]);

        expect(predicate).toHaveBeenCalledWith(
          {resource_names: [resourceName]},
          expect.any(Context),
        );
        expect(confirmationCall !== undefined).toBe(gated);
        expect(read).toHaveBeenCalledTimes(gated ? 0 : 1);
      },
    );

    it('does not load the resource when the predicate throws', async () => {
      const {read, events} = await startRun((args) =>
        (args['path'] as string).startsWith('/private'),
      );

      const [response] = events.flatMap(getFunctionResponses);
      expect(response.response).toHaveProperty('error');
      expect(read).not.toHaveBeenCalled();
    });
  });
});
