
import { useEffect, useState } from "react";
import { flushSync } from "react-dom";

import Sidebar from "./components/Sidebar";
import ChatWindow from "./components/ChatWindow";

import {
  sendMessage as sendChatMessage,
  getConversations,
  getConversation,
} from "./services/chatService";

import "./App.css";

function App() {
  const [conversations, setConversations] = useState([]);
  const [activeChat, setActiveChat] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  // Load saved conversations when RIOT opens
  useEffect(() => {
    const loadConversations = async () => {
      try {
        const data = await getConversations();
        setConversations(data);
      } catch (error) {
        console.error("Failed to load conversations:", error);
      }
    };

    loadConversations();
  }, []);

  // Create a new chat
  const createNewChat = () => {
    if (loading) return;

    setActiveChat(null);
    setMessages([]);
  };

  // Retrieve and open an existing conversation
  const selectChat = async (id) => {
    if (loading) return;

    try {
      setLoading(true);

      const conversation = await getConversation(id);

      setActiveChat(conversation.id);
      setMessages(conversation.messages);

    } catch (error) {
      console.error("Failed to retrieve conversation:", error);
    } finally {
      setLoading(false);
    }
  };

  // Add or update a conversation in the sidebar
  const updateConversation = (
    chatId,
    title,
    updatedMessages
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
            }
          : chat
      );
    });
  };

  // Send message and receive streamed response
  const sendMessage = async (text) => {
    const trimmedText = text.trim();

    if (!trimmedText || loading) return;

    const conversationId = activeChat;
    const title = trimmedText.slice(0, 30);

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
            },
          ];

          flushSync(() => {
            setMessages(streamingMessages);
          });
        }
      );

      const finalReply = result.reply || streamedReply;
      const realConversationId = result.conversationId;

      if (!finalReply || !realConversationId) {
        throw new Error("RIOT returned an incomplete response");
      }

      const finalMessages = [
        ...updatedMessages,
        {
          role: "assistant",
          content: finalReply,
        },
      ];

      setActiveChat(realConversationId);
      setMessages(finalMessages);

      updateConversation(
        realConversationId,
        title,
        finalMessages
      );

    } catch (error) {
      console.error("RIOT STREAMING ERROR:", error);

      const errorContent = streamedReply
        ? streamedReply + "\n\n[Response interrupted. Please try again.]"
        : error.message || "Unable to connect to RIOT.";

      const finalMessages = [
        ...updatedMessages,
        {
          role: "assistant",
          content: errorContent,
        },
      ];

      setMessages(finalMessages);

      // Refresh history because the user message may
      // already have been persisted by the backend.
      try {
        const data = await getConversations();
        setConversations(data);
      } catch (refreshError) {
        console.error("History refresh failed:", refreshError);
      }

    } finally {
      setLoading(false);
    }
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
        loading={loading}
      />
    </div>
  );
}

export default App;
