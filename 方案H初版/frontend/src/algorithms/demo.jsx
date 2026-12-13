// 单独预览页（开发服务器下打开 /algorithms-demo.html），不进生产构建。
// 参数：?tab=H|E|B|compare  &step=N（停在第 N 步，从 0 数；不给就自动播放）
import "../styles.css";
import "../ElevationMenu.css";
import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import { AlgorithmShowcase } from "./AlgorithmShowcase.jsx";

const q = new URLSearchParams(location.search);
const tab = q.get("tab") || "H";
const step = q.has("step") ? Number(q.get("step")) : undefined;

function Demo() {
  const [open, setOpen] = useState(true);
  return open
    ? <AlgorithmShowcase open onClose={() => setOpen(false)} initial={tab} startAt={step} />
    : <button type="button" onClick={() => setOpen(true)} style={{ margin: 40 }}>打开算法介绍</button>;
}

createRoot(document.getElementById("root")).render(<StrictMode><Demo /></StrictMode>);
