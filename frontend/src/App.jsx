import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";

import Sidebar from "./components/Sidebar";
import ChatWindow from "./components/ChatWindow";

import {
  sendMessage as sendChatMessage,
  sendStructuredMessage,
  getConversations,
  getConversation,
  getLLMConfig,
} from "./services/chatService";

import "./App.css";

function App() {
  const [conversations, setConversations] = useState([]);
  const [activeChat, setActiveChat] = useState(null);
  const [messages, setMessages] = useState([]);
  const [summaryInfo, setSummaryInfo] = useState(null);
  const [summaryUpdating, setSummaryUpdating] = useState(false);
  const [tokenUsage, setTokenUsage] = useState(null);
  const [llmConfig, setLlmConfig] = useState(null);
  const [responseMode, setResponseMode] = useState("stream");
  const [promptTemplate, setPromptTemplate] = useState("general");
  const [seedValue, setSeedValue] = useState("");
  const [loading, setLoading] = useState(false);

  const activeChatRef = useRef(null);
  const pollTimerRef = useRef(null);
  const abortControllerRef = useRef(null);

  useEffect(() => {
    activeChatRef.current = activeChat;
  }, [activeChat]);

  const clearSummaryPoll = () => {
    if (pollTimerRef.current !== null) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const stopGeneration = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  };

  useEffect(() => {
    return () => {
      clearSummaryPoll();
      stopGeneration();
    };
  }, []);

  // Load saved conversations and LLM capabilities when RIOT opens
  useEffect(() => {
    const loadInitialData = async () => {
      try {
        const data = await getConversations();
        setConversations(data);
      } catch (error) {
        console.error("Failed to load conversations:", error);
      }

      try {
        const cfg = await getLLMConfig();
        setLlmConfig(cfg);
        if (cfg?.default_prompt_template) {
          setPromptTemplate(cfg.default_prompt_template);
        }
      } catch (error) {
        console.error("Failed to load LLM config:", error);
      }
    };

    loadInitialData();
  }, []);

  // Poll briefly after background summarization is queued so the new summary appears in UI
  const scheduleSummaryRefresh = (targetChatId, previousCheckpointId, attempt = 0) => {
    clearSummaryPoll();

    if (attempt >= 5) {
      if (activeChatRef.current === targetChatId) {
        setSummaryUpdating(false);
      }
      return;
    }

    pollTimerRef.current = setTimeout(async () => {
      if (activeChatRef.current !== targetChatId) {
        return;
      }

      try {
        const refreshed = await getConversation(targetChatId);
        if (activeChatRef.current !== targetChatId) {
          return;
        }

        const checkpointChanged =
          refreshed.summary_last_message_id !== null &&
          refreshed.summary_last_message_id !== previousCheckpointId;

        if (checkpointChanged) {
          setSummaryInfo({
            summary: refreshed.summary,
            summaryLastMessageId: refreshed.summary_last_message_id,
          });
          if (refreshed.token_usage) {
            setTokenUsage(refreshed.token_usage);
          }
          setSummaryUpdating(false);
          setConversations((previous) =>
            previous.map((chat) =>
              chat.id === targetChatId
                ? {
                    ...chat,
                    summary: refreshed.summary,
                    summary_last_message_id: refreshed.summary_last_message_id,
                  }
                : chat
            )
          );
          return;
        }
      } catch (error) {
        console.error("Background summary refresh failed:", error);
      }

      scheduleSummaryRefresh(targetChatId, previousCheckpointId, attempt + 1);
    }, 1000);
  };

  const createNewChat = () => {
    if (loading) return;

    clearSummaryPoll();
    setActiveChat(null);
    setMessages([]);
    setSummaryInfo(null);
    setSummaryUpdating(false);
    setTokenUsage(null);
  };

  const selectChat = async (id) => {
    if (loading) return;

    clearSummaryPoll();
    setSummaryUpdating(false);

    try {
      setLoading(true);

      const conversation = await getConversation(id);

      setActiveChat(conversation.id);
      setMessages(conversation.messages);
      setSummaryInfo(
        conversation.summary
          ? {
              summary: conversation.summary,
              summaryLastMessageId: conversation.summary_last_message_id,
            }
          : null
      );
      setTokenUsage(conversation.token_usage ?? null);
    } catch (error) {
      console.error("Failed to retrieve conversation:", error);
    } finally {
      setLoading(false);
    }
  };

  const updateConversation = (
    chatId,
    title,
    updatedMessages,
    summary = null,
    summaryLastMessageId = null
  ) => {
    setConversations((previous) => {
      const existing = previous.find(
        (chat) => chat.id === chatId
      );

      if (!existing) {
        return [
          {
            id: chatId,
            title,
            messages: updatedMessages,
            summary,
            summary_last_message_id: summaryLastMessageId,
          },
          ...previous,
        ];
      }

      return previous.map((chat) =>
        chat.id === chatId
          ? {
              ...chat,
              title,
              messages: updatedMessages,
              summary: summary ?? chat.summary,
              summary_last_message_id:
                summaryLastMessageId ?? chat.summary_last_message_id,
            }
          : chat
      );
    });
  };

  const buildGenerationOptions = () => {
    const parsedSeed =
      seedValue.trim() !== "" && Number.isInteger(Number(seedValue))
        ? Number(seedValue)
        : null;

    return {
      promptTemplate,
      generationConfig:
        parsedSeed !== null
          ? { prompt_template: promptTemplate, seed: parsedSeed }
          : { prompt_template: promptTemplate },
    };
  };

  const sendMessage = async (text) => {
    const trimmedText = text.trim();

    if (!trimmedText || loading) return;

    clearSummaryPoll();
    stopGeneration();

    const controller = new AbortController();
    abortControllerRef.current = controller;

    const conversationId = activeChat;
    const title = trimmedText.slice(0, 30);
    const requestOptions = {
      ...buildGenerationOptions(),
      signal: controller.signal,
    };

    const updatedMessages = [
      ...messages,
      {
        role: "user",
        content: trimmedText,
      },
    ];

    let streamedReply = "";

    setMessages(updatedMessages);
    setLoading(true);

    try {
      if (responseMode === "structured") {
        const result = await sendStructuredMessage(
          trimmedText,
          conversationId,
          requestOptions
        );

        const realConversationId = result.conversation_id;
        const assistantMessage = {
          id: result.assistant_message_id ?? undefined,
          role: "assistant",
          content: result.data.answer,
          structuredData: result.data,
          metadata: result.metadata ?? null,
          isStreaming: false,
        };

        const finalMessages = [...updatedMessages, assistantMessage];
        setActiveChat(realConversationId);
        activeChatRef.current = realConversationId;
        setMessages(finalMessages);

        if (result.conversation_usage) {
          setTokenUsage(result.conversation_usage);
        }

        updateConversation(realConversationId, title, finalMessages);
        return;
      }

      const result = await sendChatMessage(
        trimmedText,
        conversationId,
        (chunk) => {
          streamedReply += chunk;

          const streamingMessages = [
            ...updatedMessages,
            {
              role: "assistant",
              content: streamedReply,
              isStreaming: true,
            },
          ];

          flushSync(() => {
            setMessages(streamingMessages);
          });
        },
        requestOptions
      );

      const finalReply = result.reply || streamedReply;
      const realConversationId = result.conversationId;

      if (!finalReply || !realConversationId) {
        throw new Error("RIOT returned an incomplete response");
      }

      const finalMessages = [
        ...updatedMessages,
        {
          id: result.assistantMessageId ?? undefined,
          role: "assistant",
          content: finalReply,
          metadata: result.metadata ?? null,
          isStreaming: false,
        },
      ];

      setActiveChat(realConversationId);
      activeChatRef.current = realConversationId;
      setMessages(finalMessages);

      if (result.summary) {
        setSummaryInfo({
          summary: result.summary,
          summaryLastMessageId: result.summaryLastMessageId,
        });
      }

      if (result.conversationUsage) {
        setTokenUsage(result.conversationUsage);
      }

      updateConversation(
        realConversationId,
        title,
        finalMessages,
        result.summary,
        result.summaryLastMessageId
      );

      if (result.summaryQueued) {
        setSummaryUpdating(true);
        scheduleSummaryRefresh(realConversationId, result.summaryLastMessageId);
      }
    } catch (error) {
      const wasCancelled =
        error?.name === "AbortError" || controller.signal.aborted;

      if (wasCancelled) {
        const stoppedContent = streamedReply
          ? streamedReply + "\n\n*[Generation stopped.]*"
          : "*[Generation stopped.]*";

        setMessages([
          ...updatedMessages,
          {
            role: "assistant",
            content: stoppedContent,
            isStreaming: false,
            isError: false,
            retryText: trimmedText,
          },
        ]);
        return;
      }

      console.error("RIOT CHAT ERROR:", error);

      const errorContent = streamedReply
        ? streamedReply + "\n\n[Response interrupted. Please try again.]"
        : error.message || "Unable to connect to RIOT.";

      const finalMessages = [
        ...updatedMessages,
        {
          role: "assistant",
          content: errorContent,
          isStreaming: false,
          isError: true,
          retryText: trimmedText,
        },
      ];

      setMessages(finalMessages);

      try {
        const data = await getConversations();
        setConversations(data);
      } catch (refreshError) {
        console.error("History refresh failed:", refreshError);
      }
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      setLoading(false);
    }
  };

  const retryMessage = (promptText) => {
    if (loading || !promptText) return;
    sendMessage(promptText);
  };

  return (
    <div className="app-container">
      <Sidebar
        conversations={conversations}
        activeChat={activeChat}
        onNewChat={createNewChat}
        onSelectChat={selectChat}
      />

      <ChatWindow
        messages={messages}
        onSend={sendMessage}
        onStop={stopGeneration}
        onRetry={retryMessage}
        loading={loading}
        summaryInfo={summaryInfo}
        summaryUpdating={summaryUpdating}
        tokenUsage={tokenUsage}
        llmConfig={llmConfig}
        responseMode={responseMode}
        onResponseModeChange={setResponseMode}
        promptTemplate={promptTemplate}
        onPromptTemplateChange={setPromptTemplate}
        seedValue={seedValue}
        onSeedChange={setSeedValue}
      />
    </div>
  );
}

export default App;
