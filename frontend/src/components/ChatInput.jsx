import { useState } from "react";
import { ArrowUp } from "lucide-react";

function ChatInput({ onSend, loading }) {
  const [input, setInput] = useState("");

  const handleSubmit = (e) => {
    e.preventDefault();

    if (!input.trim() || loading) return;

    onSend(input.trim());
    setInput("");
  };

  return (
    <form className="chat-input-container" onSubmit={handleSubmit}>
      <input
        value={input}
        onChange={(e) => setInput(e.target.value)}
        placeholder="Message RIOT..."
        disabled={loading}
      />

      <button type="submit" disabled={!input.trim() || loading}>
        <ArrowUp size={20} />
      </button>
    </form>
  );
}

export default ChatInput;