import { useEffect, useRef, useState } from "react";
import {
  Brain,
  ChevronDown,
  ChevronUp,
  Coins,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import Message from "./Message";
import ChatInput from "./ChatInput";

const formatUsd = (amount) => {
  if (amount == null || amount === 0) return "$0.00";
  if (amount < 0.0001) return `$${amount.toFixed(6)}`;
  return `$${amount.toFixed(4)}`;
};

function ChatWindow({
  messages,
  onSend,
  onStop,
  onRetry,
  loading,
  summaryInfo,
  summaryUpdating,
  tokenUsage,
  llmConfig,
  responseMode,
  onResponseModeChange,
  promptTemplate,
  onPromptTemplateChange,
  seedValue,
  onSeedChange,
}) {
  const messagesAreaRef = useRef(null);
  const shouldAutoScrollRef = useRef(true);
  const [summaryExpanded, setSummaryExpanded] = useState(false);
  const [usageExpanded, setUsageExpanded] = useState(false);
  const [configExpanded, setConfigExpanded] = useState(false);

  const handleScroll = () => {
    const el = messagesAreaRef.current;
    if (!el) return;

    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom < 100;
  };

  useEffect(() => {
    const el = messagesAreaRef.current;
    if (!el) return;

    const lastMessage = messages[messages.length - 1];
    if (lastMessage?.role === "user") {
      shouldAutoScrollRef.current = true;
    }

    if (shouldAutoScrollRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages, loading]);

  const showThinking =
    loading && messages[messages.length - 1]?.role !== "assistant";

  const hasSummaryPanel = Boolean(summaryInfo?.summary || summaryUpdating);
  const hasTokenUsage = Boolean(tokenUsage && tokenUsage.total_tokens > 0);
  const templates = llmConfig?.prompt_templates ?? [];

  return (
    <main className="chat-window">
      <header className="chat-header">
        <span>RIOT AI</span>
        <div className="header-right">
          <button
            type="button"
            className={`usage-pill ${configExpanded ? "active" : ""}`}
            onClick={() => setConfigExpanded((prev) => !prev)}
            title="Configure prompt template and output mode"
          >
            <SlidersHorizontal size={13} />
            <span>{responseMode === "structured" ? "JSON" : "Stream"}</span>
            <span className="usage-pill-sep">·</span>
            <span>{promptTemplate}</span>
            {configExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>

          {hasTokenUsage && (
            <button
              type="button"
              className="usage-pill"
              onClick={() => setUsageExpanded((prev) => !prev)}
              title="Toggle conversation token economics"
            >
              <Coins size={13} />
              <span>{tokenUsage.total_tokens.toLocaleString()} tok</span>
              <span className="usage-pill-sep">·</span>
              <span>{formatUsd(tokenUsage.total_cost_usd)}</span>
              <span
                className={`usage-source-tag ${
                  tokenUsage.exact_turns > 0 ? "exact" : "est"
                }`}
              >
                {tokenUsage.exact_turns > 0 && tokenUsage.estimated_turns === 0
                  ? "Actual"
                  : tokenUsage.exact_turns > 0
                  ? "Mixed"
                  : "Est."}
              </span>
              {usageExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>
          )}

          <span className="status">
            <span className="status-dot" />
            Assistant
          </span>
        </div>
      </header>

      {configExpanded && (
        <section className="config-panel" aria-label="Model and prompt configuration">
          <div className="config-grid">
            <div className="config-field">
              <label className="usage-label" htmlFor="riot-response-mode">
                Response Mode
              </label>
              <div className="mode-toggle" id="riot-response-mode">
                <button
                  type="button"
                  className={responseMode === "stream" ? "active" : ""}
                  onClick={() => onResponseModeChange("stream")}
                >
                  Streaming Markdown
                </button>
                <button
                  type="button"
                  className={responseMode === "structured" ? "active" : ""}
                  onClick={() => onResponseModeChange("structured")}
                >
                  Structured JSON
                </button>
              </div>
            </div>

            <div className="config-field">
              <label className="usage-label" htmlFor="riot-prompt-template">
                Prompt Template
              </label>
              <select
                id="riot-prompt-template"
                className="config-select"
                value={promptTemplate}
                onChange={(e) => onPromptTemplateChange(e.target.value)}
              >
                {(templates.length > 0
                  ? templates
                  : [{ id: "general", name: "General Assistant" }]
                ).map((tpl) => (
                  <option key={tpl.id} value={tpl.id}>
                    {tpl.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="config-field">
              <label className="usage-label" htmlFor="riot-seed">
                Seed (optional)
              </label>
              <input
                id="riot-seed"
                type="number"
                className="config-input"
                placeholder="Auto"
                value={seedValue}
                onChange={(e) => onSeedChange(e.target.value)}
              />
            </div>
          </div>

          {llmConfig?.notes && llmConfig.notes.length > 0 && (
            <div className="config-notes">
              {llmConfig.notes.map((note, idx) => (
                <p key={idx}>{note}</p>
              ))}
            </div>
          )}
        </section>
      )}

      {usageExpanded && hasTokenUsage && (
        <section className="usage-panel" aria-label="Token economics">
          <div className="usage-grid">
            <div className="usage-stat">
              <span className="usage-label">Input Tokens</span>
              <span className="usage-value">
                {tokenUsage.total_input_tokens.toLocaleString()}
              </span>
              <span className="usage-sub">
                Actual: {tokenUsage.actual_input_tokens.toLocaleString()} · Est:{" "}
                {tokenUsage.estimated_input_tokens.toLocaleString()}
              </span>
            </div>

            <div className="usage-stat">
              <span className="usage-label">Output Tokens</span>
              <span className="usage-value">
                {tokenUsage.total_output_tokens.toLocaleString()}
              </span>
              <span className="usage-sub">
                Actual: {tokenUsage.actual_output_tokens.toLocaleString()} · Est:{" "}
                {tokenUsage.estimated_output_tokens.toLocaleString()}
              </span>
            </div>

            <div className="usage-stat">
              <span className="usage-label">Estimated Cost</span>
              <span className="usage-value">
                {formatUsd(tokenUsage.total_cost_usd)}
              </span>
              <span className="usage-sub">
                Exact turns: {tokenUsage.exact_turns} · Est turns:{" "}
                {tokenUsage.estimated_turns}
              </span>
            </div>

            {tokenUsage.context_budget && (
              <div className="usage-stat">
                <span className="usage-label">Context Budget</span>
                <span className="usage-value">
                  {tokenUsage.context_budget.max_input_tokens.toLocaleString()} in
                </span>
                <span className="usage-sub">
                  Max out: {tokenUsage.context_budget.max_output_tokens.toLocaleString()} ·
                  Prompt cap:{" "}
                  {tokenUsage.context_budget.max_user_message_tokens.toLocaleString()}
                </span>
              </div>
            )}
          </div>
        </section>
      )}

      {hasSummaryPanel && (
        <section className="memory-panel" aria-label="Conversation summary">
          <div className="memory-header">
            <div className="memory-title">
              <Brain size={15} />
              <span>Long-term Memory</span>
              {summaryUpdating ? (
                <span className="memory-badge updating">Updating...</span>
              ) : (
                summaryInfo?.summaryLastMessageId != null && (
                  <span className="memory-badge">
                    Checkpoint #{summaryInfo.summaryLastMessageId}
                  </span>
                )
              )}
            </div>

            {summaryInfo?.summary && (
              <button
                type="button"
                className="memory-toggle"
                onClick={() => setSummaryExpanded((prev) => !prev)}
              >
                {summaryExpanded ? (
                  <>
                    <span>Hide summary</span>
                    <ChevronUp size={14} />
                  </>
                ) : (
                  <>
                    <span>Show summary</span>
                    <ChevronDown size={14} />
                  </>
                )}
              </button>
            )}
          </div>

          {summaryExpanded && summaryInfo?.summary && (
            <div className="memory-content">{summaryInfo.summary}</div>
          )}
        </section>
      )}

      <div
        className="messages-area"
        ref={messagesAreaRef}
        onScroll={handleScroll}
      >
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
            <Message
              key={message.id ?? index}
              message={message}
              onSuggestionClick={onSend}
              onRetry={onRetry}
            />
          ))
        )}

        {showThinking && (
          <div className="typing">
            {responseMode === "structured"
              ? "RIOT is generating structured JSON..."
              : "RIOT is thinking..."}
          </div>
        )}
      </div>

      <div className="input-section">
        <ChatInput onSend={onSend} onStop={onStop} loading={loading} />
        <p>RIOT can make mistakes. Verify important information.</p>
      </div>
    </main>
  );
}

export default ChatWindow;
