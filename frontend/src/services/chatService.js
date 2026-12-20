
const API_URL = "http://localhost:8000/api/v1";

// Retrieve all conversations for the sidebar
export const getConversations = async () => {
  const response = await fetch(`${API_URL}/conversations`);

  if (!response.ok) {
    throw new Error("Failed to load conversations");
  }

  return response.json();
};

// Retrieve one conversation with its messages
export const getConversation = async (conversationId) => {
  const response = await fetch(
    `${API_URL}/conversations/${conversationId}`
  );

  if (!response.ok) {
    throw new Error("Failed to load conversation");
  }

  return response.json();
};

// Retrieve token usage summary for one conversation
export const getConversationUsage = async (conversationId) => {
  const response = await fetch(
    `${API_URL}/conversations/${conversationId}/usage`
  );

  if (!response.ok) {
    throw new Error("Failed to load conversation token usage");
  }

  return response.json();
};

// Retrieve LLM capabilities and prompt templates
export const getLLMConfig = async () => {
  const response = await fetch(`${API_URL}/config/llm`);

  if (!response.ok) {
    throw new Error("Failed to load LLM configuration");
  }

  return response.json();
};

// Send a message expecting a validated structured JSON response
export const sendStructuredMessage = async (
  message,
  conversationId,
  options = {}
) => {
  const response = await fetch(`${API_URL}/chat/structured/detailed`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    signal: options.signal,
    body: JSON.stringify({
      message,
      conversation_id: conversationId,
      prompt_template: options.promptTemplate || null,
      generation_config: options.generationConfig || null,
    }),
  });

  if (!response.ok) {
    let errorDetail = `RIOT API failed: ${response.status}`;
    try {
      const errorBody = await response.json();
      if (errorBody?.detail) {
        errorDetail = errorBody.detail;
      }
    } catch {
      // Use default error
    }
    throw new Error(errorDetail);
  }

  return response.json();
};

// Send a message and receive the response through SSE
export const sendMessage = async (
  message,
  conversationId,
  onChunk,
  options = {}
) => {
  const response = await fetch(`${API_URL}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    cache: "no-store",
    signal: options.signal,
    body: JSON.stringify({
      message,
      conversation_id: conversationId,
      prompt_template: options.promptTemplate || null,
      generation_config: options.generationConfig || null,
    }),
  });

  if (!response.ok) {
    let errorDetail = `RIOT API failed: ${response.status}`;

    try {
      const errorBody = await response.json();
      if (errorBody?.detail) {
        errorDetail = errorBody.detail;
      }
    } catch {
      // Use default error
    }

    throw new Error(errorDetail);
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  let buffer = "";
  let fullText = "";
  let completed = false;
  let returnedConversationId = conversationId;
  let assistantMessageId = null;
  let assistantMetadata = null;
  let summary = null;
  let summaryLastMessageId = null;
  let summaryQueued = false;
  let conversationUsage = null;

  const processEvent = (event) => {
    const lines = event
      .split(/\r?\n/)
      // Ignore SSE keep-alive comment lines (starting with ':')
      .filter((line) => line && !line.startsWith(":"));

    if (lines.length === 0) return;

    const eventType = lines
      .find((line) => line.startsWith("event:"))
      ?.slice(6)
      .trim();

    const data = lines
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");

    if (!data) return;

    if (data === "[DONE]") {
      completed = true;
      return;
    }

    let parsed;
    try {
      parsed = JSON.parse(data);
    } catch {
      if (eventType === "error") {
        throw new Error(data || "RIOT streaming failed");
      }
      throw new Error("Received malformed SSE event from RIOT");
    }

    if (eventType === "error") {
      throw new Error(parsed.detail || "RIOT streaming failed");
    }

    if (eventType === "conversation") {
      returnedConversationId = parsed.conversation_id;
      assistantMessageId = parsed.assistant_message_id ?? null;
      assistantMetadata = parsed.metadata ?? null;
      summary = parsed.summary ?? null;
      summaryLastMessageId = parsed.summary_last_message_id ?? null;
      summaryQueued = Boolean(parsed.summary_queued);
      conversationUsage = parsed.conversation_usage ?? null;
      return;
    }

    if (parsed && typeof parsed.text === "string" && parsed.text.length > 0) {
      fullText += parsed.text;
      onChunk?.(parsed.text);
    }
  };

  try {
    while (true) {
      if (options.signal?.aborted) {
        const abortErr = new Error("Generation cancelled");
        abortErr.name = "AbortError";
        throw abortErr;
      }

      const { value, done } = await reader.read();

      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split(/\r?\n\r?\n/);
      buffer = events.pop() || "";

      for (const event of events) {
        processEvent(event);
      }
    }

    buffer += decoder.decode();

    if (buffer.trim()) {
      processEvent(buffer);
    }

    if (!completed) {
      throw new Error("RIOT stream ended unexpectedly");
    }

    return {
      reply: fullText,
      conversationId: returnedConversationId,
      assistantMessageId,
      metadata: assistantMetadata,
      summary,
      summaryLastMessageId,
      summaryQueued,
      conversationUsage,
    };

  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Lock may already be released
    }
  }
};
