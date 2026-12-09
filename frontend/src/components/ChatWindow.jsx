import { Sparkles } from "lucide-react";
import Message from "./Message";
import ChatInput from "./ChatInput";

function ChatWindow({ messages, onSend, loading }) {
  return (
    <main className="chat-window">
      <header className="chat-header">
        <span>RIOT AI</span>
        <span className="status">
          <span className="status-dot" />
          Assistant
        </span>
      </header>

      <div className="messages-area">
        {messages.length === 0 ? (
          <div className="welcome">
            <div className="welcome-icon">
              <Sparkles size={30} />
            </div>

            <h1>What can I help you with?</h1>
            <p>Ask RIOT anything. Let's figure it out together.</p>
          </div>
        ) : (
          messages.map((message, index) => (
            <Message key={index} message={message} />
          ))
        )}

        {loading && <div className="typing">RIOT is thinking...</div>}
      </div>

      <div className="input-section">
        <ChatInput onSend={onSend} loading={loading} />
        <p>RIOT can make mistakes. Verify important information.</p>
      </div>
    </main>
  );
}

export default ChatWindow;