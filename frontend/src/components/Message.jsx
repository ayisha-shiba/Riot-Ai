import { useState } from "react";
import { RotateCcw } from "lucide-react";
import MarkdownRenderer from "./MarkdownRenderer";
import StructuredMessage from "./StructuredMessage";

const formatCost = (amount) => {
  if (amount == null) return null;
  if (amount === 0) return "$0.00";
  if (amount < 0.0001) return `$${amount.toFixed(6)}`;
  return `$${amount.toFixed(4)}`;
};

function Message({ message, onSuggestionClick, onRetry }) {
  const isUser = message.role === "user";
  const metadata = !isUser ? message.metadata : null;
  const structuredData = !isUser
    ? message.structuredData ?? metadata?.structured_data ?? null
    : null;
  const [showDetails, setShowDetails] = useState(false);

  const inputTokens =
    metadata?.input_tokens ?? metadata?.estimated_input_tokens ?? null;
  const outputTokens =
    metadata?.output_tokens ?? metadata?.estimated_output_tokens ?? null;
  const formattedCost = formatCost(metadata?.estimated_cost_usd);
  const ctx = metadata?.context_window;

  return (
    <div className={`message-row ${isUser ? "user-row" : "ai-row"}`}>
      {!isUser && <div className="ai-avatar">R</div>}

      <div className={isUser ? "user-message-body" : "ai-message-body"}>
        <div
          className={`message-bubble ${isUser ? "user-bubble" : "ai-bubble"} ${
            structuredData ? "structured-bubble" : ""
          } ${message.isError ? "error-bubble" : ""}`}
        >
          {isUser ? (
            message.content
          ) : structuredData ? (
            <StructuredMessage
              data={structuredData}
              onSuggestionClick={onSuggestionClick}
            />
          ) : (
            <>
              <MarkdownRenderer content={message.content} />
              {message.isStreaming && (
                <span className="streaming-cursor" aria-hidden="true" />
              )}
            </>
          )}
        </div>

        {!isUser && message.isError && message.retryText && onRetry && (
          <button
            type="button"
            className="retry-button"
            onClick={() => onRetry(message.retryText)}
          >
            <RotateCcw size={12} />
            <span>Retry</span>
          </button>
        )}

        {metadata && (
          <div className="message-meta">
            <div className="message-meta-bar">
              {metadata.model && (
                <span className="message-meta-item">{metadata.model}</span>
              )}
              {metadata.prompt_template && (
                <span className="message-meta-item">
                  {metadata.prompt_template}
                </span>
              )}
              {inputTokens != null && outputTokens != null ? (
                <span className="message-meta-item">
                  {inputTokens} in / {outputTokens} out
                </span>
              ) : (
                outputTokens != null && (
                  <span className="message-meta-item">{outputTokens} tok</span>
                )
              )}
              {formattedCost && (
                <span className="message-meta-item">{formattedCost}</span>
              )}
              {metadata.latency_ms != null && (
                <span className="message-meta-item">
                  {metadata.latency_ms} ms
                </span>
              )}
              {metadata.is_exact != null && (
                <span
                  className={`message-meta-badge ${
                    metadata.is_exact ? "exact" : "est"
                  }`}
                >
                  {metadata.is_exact ? "Actual" : "Est."}
                </span>
              )}
              {metadata.summary_used && (
                <span className="message-meta-badge">Memory</span>
              )}

              <button
                type="button"
                className="message-meta-toggle"
                onClick={() => setShowDetails((prev) => !prev)}
              >
                {showDetails ? "Hide details" : "Details"}
              </button>
            </div>

            {showDetails && (
              <div className="message-meta-details">
                {metadata.provider && <span>Provider: {metadata.provider}</span>}
                {metadata.framework && <span>Pipeline: {metadata.framework}</span>}
                {metadata.finish_reason && (
                  <span>Finish: {metadata.finish_reason}</span>
                )}
                {metadata.chunk_count != null && (
                  <span>Chunks: {metadata.chunk_count}</span>
                )}
                {metadata.validation_attempts != null && (
                  <span>Schema attempts: {metadata.validation_attempts}</span>
                )}
                {metadata.usage_source && (
                  <span>Usage source: {metadata.usage_source}</span>
                )}
                {metadata.actual_input_tokens != null && (
                  <span>
                    Exact in/out: {metadata.actual_input_tokens} /{" "}
                    {metadata.actual_output_tokens}
                  </span>
                )}
                {metadata.estimated_input_tokens != null && (
                  <span>
                    Tiktoken est in/out: {metadata.estimated_input_tokens} /{" "}
                    {metadata.estimated_output_tokens}
                  </span>
                )}
                {ctx && (
                  <span>
                    Context: {ctx.kept_history_count} kept /{" "}
                    {ctx.dropped_history_count} dropped
                  </span>
                )}
                {Array.isArray(metadata.parameters_ignored) &&
                  metadata.parameters_ignored.length > 0 && (
                    <span>
                      Skipped params: {metadata.parameters_ignored.join(", ")}
                    </span>
                  )}
                {ctx?.summary_compressed && <span>Summary compressed</span>}
                {ctx?.user_message_truncated && <span>Prompt truncated</span>}
                {metadata.summary_last_message_id != null && (
                  <span>Checkpoint: #{metadata.summary_last_message_id}</span>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default Message;
