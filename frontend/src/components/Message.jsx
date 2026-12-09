function Message({ message }) {
  const isUser = message.role === "user";

  return (
    <div className={`message-row ${isUser ? "user-row" : "ai-row"}`}>
      {!isUser && <div className="ai-avatar">R</div>}

      <div className={`message-bubble ${isUser ? "user-bubble" : "ai-bubble"}`}>
        {message.content}
      </div>
    </div>
  );
}

export default Message;