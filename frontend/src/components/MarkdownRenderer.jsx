import { useState } from "react";
import { Check, Copy } from "lucide-react";

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="md-code-block">
      <div className="md-code-header">
        <span className="md-code-lang">{language || "code"}</span>
        <button
          type="button"
          className="md-copy-btn"
          onClick={handleCopy}
          title="Copy code"
        >
          {copied ? <Check size={12} /> : <Copy size={12} />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

function renderInline(text, keyPrefix) {
  // Tokenize inline code, bold, and italic without dangerouslySetInnerHTML
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
  const parts = text.split(pattern);

  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code key={key} className="md-inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length >= 2) {
      return <em key={key}>{part.slice(1, -1)}</em>;
    }
    return part;
  });
}

function renderTextBlocks(text, blockKey) {
  const lines = text.split(/\r?\n/);
  const elements = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Headings
    const headingMatch = line.match(/^(#{1,3})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const Tag = level === 1 ? "h3" : level === 2 ? "h4" : "h5";
      elements.push(
        <Tag key={`${blockKey}-h-${i}`} className="md-heading">
          {renderInline(headingMatch[2], `${blockKey}-h-${i}`)}
        </Tag>
      );
      i += 1;
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
        i += 1;
      }
      elements.push(
        <ul key={`${blockKey}-ul-${i}`} className="md-list">
          {items.map((item, idx) => (
            <li key={`${blockKey}-li-${i}-${idx}`}>
              {renderInline(item, `${blockKey}-li-${i}-${idx}`)}
            </li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
        i += 1;
      }
      elements.push(
        <ol key={`${blockKey}-ol-${i}`} className="md-list md-ol">
          {items.map((item, idx) => (
            <li key={`${blockKey}-oli-${i}-${idx}`}>
              {renderInline(item, `${blockKey}-oli-${i}-${idx}`)}
            </li>
          ))}
        </ol>
      );
      continue;
    }

    // Paragraph (join consecutive plain lines until blank line or block starter)
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,3})\s+/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }
    elements.push(
      <p key={`${blockKey}-p-${i}`} className="md-paragraph">
        {renderInline(paraLines.join("\n"), `${blockKey}-p-${i}`)}
      </p>
    );
  }

  return elements;
}

function MarkdownRenderer({ content }) {
  if (!content) return null;

  // Split fenced code blocks; handle unclosed fence gracefully while streaming
  const segments = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      segments.push({
        type: "text",
        value: content.slice(lastIndex, match.index),
      });
    }
    segments.push({
      type: "code",
      language: match[1] || "",
      value: match[2].replace(/\n$/, ""),
    });
    lastIndex = fenceRegex.lastIndex;
  }

  if (lastIndex < content.length) {
    const tail = content.slice(lastIndex);
    const openFence = tail.match(/^([\s\S]*?)```([a-zA-Z0-9_-]*)\r?\n([\s\S]*)$/);
    if (openFence) {
      if (openFence[1]) {
        segments.push({ type: "text", value: openFence[1] });
      }
      segments.push({
        type: "code",
        language: openFence[2] || "",
        value: openFence[3],
      });
    } else {
      segments.push({ type: "text", value: tail });
    }
  }

  return (
    <div className="md-root">
      {segments.map((seg, idx) =>
        seg.type === "code" ? (
          <CodeBlock key={`code-${idx}`} language={seg.language} code={seg.value} />
        ) : (
          <div key={`text-${idx}`}>{renderTextBlocks(seg.value, `b-${idx}`)}</div>
        )
      )}
    </div>
  );
}

export default MarkdownRenderer;
