import { useState } from "react";
import { ArrowUp, Square } from "lucide-react";

function ChatInput({ onSend, onStop, loading }) {
  const [input, setInput] = useState("");

  const handleSubmit = (e) => {
    e.preventDefault();

    if (loading) {
      onStop?.();
      return;
    }

    if (!input.trim()) return;

    onSend(input.trim());
    setInput("");
  };

  const handleKeyDown = (e) => {
    if (e.key === "Escape" && loading) {
      e.preventDefault();
      onStop?.();
    }
  };

  return (
    <form className="chat-input-container" onSubmit={handleSubmit}>
      <input
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={loading ? "Generating response... (Esc to stop)" : "Message RIOT..."}
        disabled={loading}
      />

      {loading ? (
        <button
          type="button"
          className="stop-button"
          onClick={onStop}
          title="Stop generating (Esc)"
          aria-label="Stop generating"
        >
          <Square size={15} fill="currentColor" />
        </button>
      ) : (
        <button
          type="submit"
          disabled={!input.trim()}
          title="Send message"
          aria-label="Send message"
        >
          <ArrowUp size={20} />
        </button>
      )}
    </form>
  );
}

export default ChatInput;
