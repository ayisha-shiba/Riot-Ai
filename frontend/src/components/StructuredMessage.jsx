import { useState } from "react";
import { AlertTriangle, Code2, Sparkles } from "lucide-react";
import MarkdownRenderer from "./MarkdownRenderer";

function StructuredMessage({ data, onSuggestionClick }) {
  const [showRawJson, setShowRawJson] = useState(false);

  if (!data) return null;

  return (
    <div className="structured-card">
      <div className="structured-header">
        <span className="structured-tag">
          <Code2 size={12} />
          Structured JSON
        </span>
        {data.confidence && (
          <span className={`confidence-badge confidence-${data.confidence}`}>
            Confidence: {data.confidence}
          </span>
        )}
      </div>

      <div className="structured-answer">
        <MarkdownRenderer content={data.answer} />
      </div>

      {data.summary && (
        <div className="structured-summary">
          <span className="structured-label">Summary</span>
          <p>{data.summary}</p>
        </div>
      )}

      {Array.isArray(data.limitations) && data.limitations.length > 0 && (
        <div className="structured-limitations">
          <span className="structured-label">
            <AlertTriangle size={12} />
            Limitations & Assumptions
          </span>
          <ul>
            {data.limitations.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {Array.isArray(data.suggestions) && data.suggestions.length > 0 && (
        <div className="structured-suggestions">
          <span className="structured-label">
            <Sparkles size={12} />
            Follow-up Suggestions
          </span>
          <div className="suggestion-chips">
            {data.suggestions.map((suggestion, idx) => (
              <button
                key={idx}
                type="button"
                className="suggestion-chip"
                onClick={() => onSuggestionClick?.(suggestion)}
              >
                {suggestion}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="structured-footer">
        <button
          type="button"
          className="message-meta-toggle"
          onClick={() => setShowRawJson((prev) => !prev)}
        >
          {showRawJson ? "Hide raw JSON" : "View raw JSON"}
        </button>
      </div>

      {showRawJson && (
        <pre className="structured-raw-json">
          <code>{JSON.stringify(data, null, 2)}</code>
        </pre>
      )}
    </div>
  );
}

export default StructuredMessage;
