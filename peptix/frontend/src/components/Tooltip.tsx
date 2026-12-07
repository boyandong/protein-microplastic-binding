import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

interface Props {
  content: string;
  children: ReactNode;
  className?: string;
}

export function Tooltip({ content, children, className = "" }: Props) {
  const anchorRef = useRef<HTMLDivElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ left: number; top: number; below: boolean }>({
    left: 0,
    top: 0,
    below: false,
  });

  useLayoutEffect(() => {
    if (!open || !content || !anchorRef.current) return;
    const rect = anchorRef.current.getBoundingClientRect();
    const tipWidth = tipRef.current?.offsetWidth ?? 240;
    const half = tipWidth / 2;
    const vw = document.documentElement.clientWidth;
    const below = rect.top < 96;
    const center = rect.left + rect.width / 2;
    const clampedLeft = Math.max(half + 14, Math.min(vw - half - 14, center));
    setPos({
      left: clampedLeft,
      top: below ? rect.bottom + 8 : rect.top - 8,
      below,
    });
  }, [open, content]);

  const show = () => {
    if (content) setOpen(true);
  };
  const hide = () => setOpen(false);

  return (
    <div
      ref={anchorRef}
      className={`tooltip-anchor${className ? ` ${className}` : ""}`}
      onMouseEnter={show}
      onMouseLeave={hide}
      onFocus={show}
      onBlur={hide}
      title={content || undefined}
    >
      {children}
      {open && content && (
        <div
          ref={tipRef}
          role="tooltip"
          className={`floating-tooltip${pos.below ? " below" : ""}`}
          style={{ left: pos.left, top: pos.top }}
        >
          {content}
        </div>
      )}
    </div>
  );
}
