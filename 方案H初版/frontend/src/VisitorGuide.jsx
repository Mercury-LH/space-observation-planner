import { useId, useRef, useState } from "react";
import {
  ArrowRightIcon, ArrowUpRightIcon, CheckIcon, CopyIcon,
  DownloadSimpleIcon, FileArrowDownIcon,
} from "@phosphor-icons/react";
import { guide } from "./guideLinks";
import "./VisitorGuide.css";

const files = [
  { title: "站址模板", fields: "编号、经度、纬度、海拔（米）", name: "站址模板.txt", content: "1: 116.4,39.9,50\n2: 100.0,30.0,3000\n" },
  { title: "目标优先级模板", fields: "每行填写一个目标编号", name: "高优先级目标模板.txt", content: "26382\n16650\n" },
];

function TextFile() {
  return <svg className="template-file" width="32" height="38" viewBox="0 0 32 38" fill="none" aria-hidden="true">
    <path d="M4.5 4a3 3 0 0 1 3-3H19l9 9v24a3 3 0 0 1-3 3H7.5a3 3 0 0 1-3-3Z" fill="currentColor" fillOpacity=".08" stroke="currentColor" />
    <path d="M19 1v6a3 3 0 0 0 3 3h6" stroke="currentColor" />
    <path d="M9 15h14m-14 3.5h10" stroke="currentColor" strokeOpacity=".6" strokeLinecap="round" />
    <text x="16" y="30" fill="currentColor" textAnchor="middle" fontSize="9" fontWeight="600" fontFamily="Helvetica,Arial,sans-serif">TXT</text>
  </svg>;
}

export function TemplateMenu({ open, onDownload, onResults }) {
  return <div className="template-menu motion-popover" id="download-menu" data-open={open} inert={!open} aria-hidden={!open}>
    {files.map(file => (
      <button key={file.name} className="template-item" type="button" data-cue="download"
        onClick={() => onDownload(file.name, file.content)} aria-label={`下载${file.title}（TXT）`}>
        <TextFile />
        <span>{file.title}<small>{file.fields}</small></span>
        <DownloadSimpleIcon size={19} aria-hidden="true" />
      </button>
    ))}
    <div className="template-footer">
      <button type="button" onClick={onResults}>
        <FileArrowDownIcon size={18} aria-hidden="true" />查看运行结果
        <span>JSON / CSV</span><ArrowUpRightIcon size={15} aria-hidden="true" />
      </button>
    </div>
  </div>;
}

function GuideLink({ href, children, download = false }) {
  return <a className={download ? "guide-action" : "guide-link"} href={href} target="_blank" rel="noreferrer"
    data-cue={download ? "download" : undefined}>
    {download && <DownloadSimpleIcon size={18} aria-hidden="true" />}
    {children}
    {!download && <ArrowUpRightIcon size={15} aria-hidden="true" />}
  </a>;
}

function StartGuide({ limit, titles, onNavigate }) {
  const available = limit == null || limit >= 2;
  const steps = [
    ["configure", available ? "点「载入演示配置」，再点「保存规划配置」。" : "选一个站点和一天，点「保存规划配置」。"],
    ["run", "点「前往运行」，确认后点「开始规划」。"],
    ["results", "完成后点「查看本次结果」，查询目标或下载计划。"],
  ];
  return <>
    <div className="guide-article">
      <h3>运行一次观测规划</h3>
      <p>{available ? "用快速档为 01、02 站安排 7 月 31 日的观测。" : "先试一天的观测任务，再调整算法和环境因素。"}</p>
      <ol className="guide-steps">
        {steps.map(([page, note]) => (
          <li key={page}>
            <button type="button" onClick={() => onNavigate(page)}>{titles[page]}<ArrowUpRightIcon size={14} aria-hidden="true" /></button>
            <p>{note}</p>
          </li>
        ))}
      </ol>
    </div>
    <footer>
      <button type="button" className="guide-action" onClick={() => onNavigate("configure", available)}>
        {available ? "载入演示配置" : "前往配置"}<ArrowRightIcon size={17} aria-hidden="true" />
      </button>
      {limit != null && <span className="guide-limit">单次上限 {limit} 站天{limit === 2 && <small>2 站 × 1 天，或 1 站 × 2 天</small>}</span>}
    </footer>
  </>;
}

function Command() {
  const code = useRef(null);
  const [status, setStatus] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(guide.command);
      setStatus("已复制");
    } catch {
      // The public deployment uses HTTP. Keep the command selectable inside the modal.
      if (!code.current) return;
      window.getSelection().selectAllChildren(code.current);
      try {
        if (document.execCommand("copy")) {
          window.getSelection().removeAllRanges();
          setStatus("已复制");
          return;
        }
      } catch { /* Leave the selection intact for keyboard copy. */ }
      setStatus("请手动复制");
    }
  }
  return <div className="guide-command">
    <code ref={code}>{guide.command}</code>
    <button type="button" aria-label="复制启动命令" title="复制启动命令" onClick={copy} onBlur={() => setStatus("")}>
      {status === "已复制" ? <CheckIcon size={18} /> : <CopyIcon size={18} />}
      <span role="status">{status}</span>
    </button>
  </div>;
}

function LocalGuide() {
  return <>
    <div className="guide-article">
      <h3>在自己的电脑上运行</h3>
      <p>本地可用全部 10 个站点，最长连续规划 7 天。</p>
      <div className="guide-text">
        <h4>准备环境</h4>
        <p>支持 macOS、Linux 和 Windows（WSL）。请先安装 uv 和 Node.js 22.12 或更高版本。</p>
        <h4>启动网站</h4>
        <p>解压源码，在「方案H初版」目录打开终端，运行下方命令。</p>
        <Command />
        <p>浏览器打开 <code>{guide.local}</code>。<br />结束时，在终端按 Ctrl + C 停止服务。</p>
      </div>
    </div>
    <footer>
      <GuideLink download href={guide.source}>下载源码 ZIP</GuideLink>
      <GuideLink href={guide.deployment}>GitHub 部署指南</GuideLink>
    </footer>
  </>;
}

function PluginGuide({ onNavigate }) {
  return <>
    <div className="guide-article">
      <h3>接入自己的算法</h3>
      <p>在线可切换内置算法和观看演示。自定义 Python 算法在本地部署后加载。</p>
      <div className="guide-text">
        <h4>获取模板</h4>
        <p>打开「配置与调整」，点「接入新算法」下载模板。设置算法名称和唯一编号，在 <code>solve</code> 中编写排程逻辑。</p>
        <h4>添加插件</h4>
        <p>只将可信文件放入「方案H初版」下的 <code>plugins/algorithms/</code> 目录，文件名不要以下划线开头。</p>
        <h4>选择算法</h4>
        <p>刷新本地网页，在「规划算法」中选择新算法，保存后运行。</p>
      </div>
    </div>
    <footer>
      <button type="button" className="guide-action" onClick={() => onNavigate("configure")}>前往配置<ArrowRightIcon size={17} aria-hidden="true" /></button>
      <GuideLink href={guide.plugins}>算法接口说明</GuideLink>
    </footer>
  </>;
}

const topics = [
  ["快速体验", StartGuide],
  ["本地部署", LocalGuide],
  ["算法接入", PluginGuide],
];

export function HelpGuide(props) {
  const [page, setPage] = useState(0);
  const tabs = useRef([]);
  const id = useId();
  const Panel = topics[page][1];
  function onKeyDown(event) {
    const next = {
      ArrowRight: (page + 1) % topics.length, ArrowDown: (page + 1) % topics.length,
      ArrowLeft: (page + topics.length - 1) % topics.length, ArrowUp: (page + topics.length - 1) % topics.length,
      Home: 0, End: topics.length - 1,
    }[event.key];
    if (next == null) return;
    event.preventDefault();
    tabs.current[next].focus();
    setPage(next);
  }
  return <div className="visitor-guide">
    <div className="guide-index">
      <div role="tablist" aria-label="帮助主题" onKeyDown={onKeyDown} style={{ "--page": page }}>
        {topics.map(([title], i) => <button key={title} type="button" role="tab" ref={el => { tabs.current[i] = el; }}
          id={`${id}-tab-${i}`} aria-controls={`${id}-panel`} aria-selected={page === i}
          tabIndex={i === page ? 0 : -1} onClick={() => setPage(i)}>{title}</button>)}
      </div>
    </div>
    <section key={page} className="guide-page motion-content" role="tabpanel" tabIndex={0}
      id={`${id}-panel`} aria-labelledby={`${id}-tab-${page}`}><Panel {...props} /></section>
  </div>;
}
