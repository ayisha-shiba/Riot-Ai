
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

// Send a message and receive the response through SSE
export const sendMessage = async (
  message,
  conversationId,
  onChunk
) => {
  const response = await fetch(`${API_URL}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    cache: "no-store",
    body: JSON.stringify({
      message,
      conversation_id: conversationId,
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

  const processEvent = (event) => {
    const lines = event.split(/\r?\n/);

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

    const parsed = JSON.parse(data);

    if (eventType === "error") {
      throw new Error(parsed.detail || "RIOT streaming failed");
    }

    if (eventType === "conversation") {
      returnedConversationId = parsed.conversation_id;
      return;
    }

    if (parsed.text) {
      fullText += parsed.text;
      onChunk?.(parsed.text);
    }
  };

  try {
    while (true) {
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
    };

  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  }
};
