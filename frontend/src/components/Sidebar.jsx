import { Plus, MessageSquare, Settings, Bot } from "lucide-react";

function Sidebar({ conversations, onNewChat, onSelectChat, activeChat }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <Bot size={27} />
        <h2>RIOT</h2>
      </div>

      <button className="new-chat" onClick={onNewChat}>
        <Plus size={18} />
        New Chat
      </button>

      <p className="sidebar-heading">YOUR CHATS</p>

      <div className="conversation-list">
        {conversations.map((chat) => (
          <button
            key={chat.id}
            className={`conversation ${activeChat === chat.id ? "active" : ""}`}
            onClick={() => onSelectChat(chat.id)}
          >
            <MessageSquare size={16} />
            <span>{chat.title}</span>
          </button>
        ))}
      </div>

      <div className="sidebar-bottom">
        <button className="settings-button">
          <Settings size={18} />
          Settings
        </button>
      </div>
    </aside>
  );
}

export default Sidebar;