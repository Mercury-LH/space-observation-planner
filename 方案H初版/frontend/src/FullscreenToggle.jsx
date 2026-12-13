import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { CornersInIcon, CornersOutIcon } from "@phosphor-icons/react";
import "./FullscreenToggle.css";

function isFullscreen() {
  return Boolean(document.fullscreenElement || document.webkitFullscreenElement);
}

function subscribe(onChange) {
  document.addEventListener("fullscreenchange", onChange);
  document.addEventListener("webkitfullscreenchange", onChange);
  return () => {
    document.removeEventListener("fullscreenchange", onChange);
    document.removeEventListener("webkitfullscreenchange", onChange);
  };
}

export function FullscreenToggle({ showLabel = false }) {
  const active = useSyncExternalStore(subscribe, isFullscreen);
  const pending = useRef(false);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(""), 3800);
    return () => clearTimeout(timer);
  }, [notice]);

  // The algorithm player is mounted in document.body outside the React root.
  const root = document.documentElement;
  const standard = root.requestFullscreen && document.exitFullscreen;
  const webkit = root.webkitRequestFullscreen && document.webkitExitFullscreen;
  if (!active && !(standard && document.fullscreenEnabled !== false) &&
      !(webkit && document.webkitFullscreenEnabled !== false)) return null;

  async function toggle() {
    if (pending.current) return;
    pending.current = true;
    setNotice("");
    try {
      if (isFullscreen()) {
        if (document.exitFullscreen) await document.exitFullscreen();
        else await document.webkitExitFullscreen();
      } else if (standard) {
        await root.requestFullscreen({ navigationUI: "hide" });
      } else {
        await root.webkitRequestFullscreen();
      }
    } catch {
      setNotice(isFullscreen() ? "请按 Esc 退出全屏" : "浏览器未允许全屏，请从浏览器菜单进入全屏。");
    } finally {
      pending.current = false;
    }
  }

  const action = active ? "退出全屏" : "进入全屏";
  const Icon = active ? CornersInIcon : CornersOutIcon;
  return (
    <div className="screen-mode">
      <button type="button" onClick={toggle} aria-label={action} title={action} data-fullscreen={active}>
        <Icon size={26} aria-hidden="true" />
        {showLabel && <span>{active ? "退出全屏" : "全屏"}</span>}
      </button>
      <span className="screen-mode__notice" role="status">{notice}</span>
    </div>
  );
}
