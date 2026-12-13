import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { CodeIcon, CopyIcon, DownloadSimpleIcon, FilePyIcon } from "@phosphor-icons/react";
import { AuxiliaryDialog } from "./AuxiliaryDialog";
import { api } from "./plannerApi";
import "./AlgorithmGuide.css";

const sections = [
  ["算法信息", "设置唯一的 ID、显示名称和简介。ID 以大写字母开头，最多 16 个字符。", /^ALGORITHM_ID\s*=/],
  ["排程逻辑", "在 solve 中安排站点、目标、开始时间和观测时长，返回 Schedule。", /^def solve\(/],
  ["登记算法", "核对 ALGORITHM 的字段和能力声明。保存文件后刷新规划页，即可在算法列表中选择。", /^ALGORITHM\s*=/],
];

function highlight(line) {
  const tokens = line.split(/(#.*|"[^"]*"|\b(?:def|from|import|return|as|and|True|False|solve|ALGORITHM\w*)\b)/g);
  return tokens.map((part, i) => i % 2 === 0 ? part :
    <span key={i} className={part[0] === "#" ? "comment" : part[0] === '"' ? "string" : "keyword"}>{part}</span>);
}

function TemplateEditor() {
  const [template, setTemplate] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [failed, setFailed] = useState(false);
  const [step, setStep] = useState(0);
  const [feedback, setFeedback] = useState("");
  const code = useRef(null);
  const timer = useRef();
  const lines = template.split("\n");
  const marker = lines.findIndex(line => sections[step][2].test(line));

  useEffect(() => {
    let current = true;
    api("/algorithms/template").then(({ template }) => {
      if (!template) throw new Error();
      if (current) setTemplate(template);
    }).catch(() => { if (current) setFailed(true); });
    return () => { current = false; clearTimeout(timer.current); };
  }, [attempt]);

  useEffect(() => {
    const pre = code.current;
    const match = pre?.children[marker];
    if (!match) return;
    pre.scrollTo({top: match.offsetTop - 78,
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth"});
  }, [marker]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(template);
      setFeedback("已复制");
    } catch {
      if (!code.current) return;
      window.getSelection().selectAllChildren(code.current);
      setFeedback("已选中，请手动复制");
    }
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setFeedback(""), 2400);
  }
  function download() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([template], { type: "text/plain;charset=utf-8" }));
    link.download = "my_algo.py";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return <section className="algorithm-guide">
    <div className="guide-notes">
      <p>将模板保存到服务端项目的 <code>plugins/algorithms/my_algo.py</code>。文件名不要以下划线开头。</p>
      <div role="group" aria-label="定位模板代码">
        {sections.map(([title, detail], i) =>
          <button type="button" key={title} aria-pressed={i === step} onClick={() => setStep(i)}>
            <span aria-hidden="true">0{i+1}</span><strong>{title}</strong><small>{detail}</small>
          </button>)}
      </div>
      <p className="guide-mobile" key={step}>{sections[step][1]}</p>
      <details>
        <summary>示例与说明文档</summary>
        <p>示例位于 <code>plugins/examples/</code>。设置 <code>OBSPLAN_EXAMPLES=1</code> 启动服务即可载入。接入规范见 <code>docs/算法接入模板.md</code>。</p>
      </details>
    </div>
    <div className="guide-editor">
      <div className="guide-editor__bar">
        <strong><FilePyIcon aria-hidden="true" />_template.py</strong>
        <button type="button" onClick={copy} disabled={!template}><CopyIcon aria-hidden="true" />复制代码</button>
        <button type="button" onClick={download} data-cue="download" disabled={!template}><DownloadSimpleIcon aria-hidden="true" />下载模板</button>
        <span role="status">{feedback}</span>
      </div>
      {failed ? <div role="alert">无法读取模板。<button type="button" onClick={() => {setFailed(false);setAttempt(n => n+1);}}>重新读取</button></div>
        : !template ? <p role="status">正在读取模板…</p> :
          <pre className="guide-code" tabIndex={0} aria-label="Python 算法模板" ref={code}>
            {lines.map((line,i) => <span key={i} data-n={i+1} data-mark={i >= marker && marker >= 0 && i < marker+(step === 0 ? 3 : 1)}>{highlight(line)}{i < lines.length-1 ? "\n" : ""}</span>)}
          </pre>}
    </div>
  </section>;
}

export function AlgorithmGuide() {
  const [open, setOpen] = useState(false);
  const trigger = useRef(null);
  return <>
    <button type="button" className="text-link algorithm-guide__open" ref={trigger}
      aria-haspopup="dialog" onClick={() => setOpen(true)}>
      <CodeIcon aria-hidden="true" size={18} />接入新算法
    </button>
    {open && createPortal(
      <AuxiliaryDialog title="接入新算法" returnFocusRef={trigger} onClose={() => setOpen(false)}>
        <TemplateEditor />
      </AuxiliaryDialog>, document.body)}
  </>;
}
