import { useState } from "react";
import Sidebar from "./components/Sidebar";
import ChatWindow from "./components/ChatWindow";
import "./App.css";

function App() {
  const [conversations, setConversations] = useState([]);
  const [activeChat, setActiveChat] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  const createNewChat = () => {
    setActiveChat(null);
    setMessages([]);
  };

  const selectChat = (id) => {
    const selected = conversations.find((chat) => chat.id === id);

    if (selected) {
      setActiveChat(id);
      setMessages(selected.messages);
    }
  };

  const sendMessage = async (text) => {
    const chatId = activeChat || Date.now();

    const userMessage = {
      role: "user",
      content: text,
    };

    const updatedMessages = [...messages, userMessage];

    setMessages(updatedMessages);
    setActiveChat(chatId);
    setLoading(true);

    let currentConversations = conversations;

    if (!activeChat) {
      const newChat = {
        id: chatId,
        title: text.slice(0, 30),
        messages: updatedMessages,
      };

      currentConversations = [...conversations, newChat];
      setConversations(currentConversations);
    } else {
      currentConversations = conversations.map((chat) =>
        chat.id === chatId
          ? { ...chat, messages: updatedMessages }
          : chat
      );
      setConversations(currentConversations);
    }

    try {
      await new Promise((resolve) => setTimeout(resolve, 1000));

      const aiMessage = {
        role: "assistant",
        content: `Hello! I'm RIOT. I received your message: "${text}". My AI connection will be enabled once we configure the API.`,
      };

      const finalMessages = [...updatedMessages, aiMessage];

      setMessages(finalMessages);

      setConversations((previous) =>
        previous.map((chat) =>
          chat.id === chatId
            ? { ...chat, messages: finalMessages }
            : chat
        )
      );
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