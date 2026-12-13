import { useEffect, useRef, useState } from "react";
import { CaretDownIcon, PauseIcon, PlayIcon } from "@phosphor-icons/react";
import { FullscreenToggle } from "./FullscreenToggle";
import { resolveOrbitQuality } from "./orbitQuality";
import "./OrbitScene.css";

const reduced = "(prefers-reduced-motion: reduce)";
const qualityKey = "obsplan.orbit.quality";
const sources = {
  2160: "/orbit/dawn-v2-2160.mp4",
  1080: "/orbit/dawn-v2-1080.mp4",
  648: "/orbit/dawn-v1-648.mp4",
};
function readQuality() {
  try {
    const value = localStorage.getItem(qualityKey);
    if (Object.hasOwn(sources, value)) return Number(value);
  } catch { /* Storage is optional. */ }
  return 0;
}
function suggestedQuality() {
  return resolveOrbitQuality(innerWidth, innerHeight, devicePixelRatio, navigator.connection?.saveData);
}
export function OrbitScene({ audio }) {
  const film = useRef(null);
  const progress = useRef(null);
  const still = useRef(null);
  const [preference, setPreference] = useState(readQuality);
  const [automatic, setAutomatic] = useState(suggestedQuality);
  const [ceiling, setCeiling] = useState(2160);
  const quality = Math.min(preference || automatic, ceiling);
  const unavailable = !quality;
  const poster = quality === 648 ? "/orbit/dawn-v1.webp" : "/orbit/dawn-v2.webp";
  function selectQuality(event) {
    const next = Number(event.target.value);
    try { localStorage.setItem(qualityKey, String(next)); } catch { /* Keep this selection for the session. */ }
    setPreference(next);
    setCeiling(2160);
  }
  useEffect(() => {
    let timer;
    function update() {
      clearTimeout(timer);
      timer = setTimeout(() => setAutomatic(suggestedQuality()), 350);
    }
    window.addEventListener("resize", update);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("resize", update);
    };
  }, []);
  const [moving, setMoving] = useState(() =>
    !window.matchMedia(reduced).matches && !navigator.connection?.saveData);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    const motion = window.matchMedia(reduced);
    const change = () => setMoving(!motion.matches && !navigator.connection?.saveData);
    motion.addEventListener("change", change);
    return () => motion.removeEventListener("change", change);
  }, []);

  useEffect(() => {
    const element = film.current;
    let active = true;
    let timer;
    const clearWait = () => clearTimeout(timer);
    const onWait = () => {
      clearWait();
      if (!preference && quality > 648 && moving && !document.hidden)
        timer = setTimeout(() => setCeiling(quality === 2160 ? 1080 : 648), 4000);
    };
    element.addEventListener("playing", clearWait);
    element.addEventListener("waiting", onWait);
    function playWhenVisible() {
      clearWait();
      if (!moving || document.hidden || unavailable) {
        element.pause();
        return;
      }
      // Delay even assigning a source for reduced motion / data saver.
      if (element.getAttribute("src") !== sources[quality]) {
        const time = element.currentTime;
        // Keep the current frame over the poster during a quality change.
        const frame = still.current;
        if (element.readyState >= 2 && element.videoWidth) {
          frame.width = Math.min(element.videoWidth, 2560);
          frame.height = frame.width * 9 / 16;
          frame.getContext("2d")?.drawImage(element, 0, 0, frame.width, frame.height);
        }
        setLoaded(false);
        element.src = sources[quality];
        if (time > 0) element.currentTime = time;
        onWait();
      }
      element.play().catch(error => {
        if (active && error.name === "NotAllowedError") setMoving(false);
      });
    }
    playWhenVisible();
    document.addEventListener("visibilitychange", playWhenVisible);
    return () => {
      active = false;
      clearWait();
      element.removeEventListener("playing", clearWait);
      element.removeEventListener("waiting", onWait);
      element.pause();
      document.removeEventListener("visibilitychange", playWhenVisible);
    };
  }, [moving, unavailable, quality, preference]);

  useEffect(() => {
    if (!loaded || !still.current.width) return;
    // A reduced-motion browser skips the transitionend event.
    const expiry = setTimeout(() => { if (still.current) still.current.width = 0; }, 500);
    return () => clearTimeout(expiry);
  }, [loaded]);

  function updateProgress() {
    const { currentTime, duration } = film.current;
    if (progress.current && duration > 0) {
      progress.current.toggleAttribute("data-reset", currentTime < .4);
      progress.current.style.strokeDashoffset = 100 - currentTime * 100 / duration;
    }
  }
  const action = moving ? "暂停轨道动画" : "播放轨道动画";
  return (
    <>
      <div className="orbit-scene" aria-hidden="true">
        <div className="orbit-frame">
          <img alt="" src={poster} fetchPriority="high" />
          <canvas ref={still} width="0" height="0" />
          <video ref={film} muted loop playsInline disablePictureInPicture preload="none"
            data-ready={loaded && !unavailable} onPlaying={() => setLoaded(true)}
            onTransitionEnd={() => { if (loaded) still.current.width = 0; }}
            onError={() => setCeiling(quality === 2160 ? 1080 : quality === 1080 ? 648 : 0)} onTimeUpdate={updateProgress} />
        </div>
      </div>
      <div className="orbit-tools" role="group" aria-label="首页视听设置">
        <label className="orbit-quality" title="背景画质">
          <span aria-hidden="true">{quality === 2160 ? "4K" : quality ? quality + "p" : "静态"}</span>
          <CaretDownIcon size={12} aria-hidden="true" />
          <select aria-label="背景画质" value={preference} onChange={selectQuality}>
            <option value="0">自动</option>
            <option value="2160">4K 超清</option>
            <option value="1080">1080p 高清</option>
            <option value="648">648p 流畅</option>
          </select>
        </label>
        {!unavailable && <button type="button" className="orbit-play" aria-label={action}
          title={action} onClick={() => setMoving(active => !active)}>
          <svg className="orbit-progress" viewBox="0 0 36 36" aria-hidden="true">
            <circle cx="18" cy="18" r="16.5" opacity=".27"/>
            <circle ref={progress} cx="18" cy="18" r="16.5" pathLength="100" strokeDasharray="100" strokeDashoffset="100" />
          </svg>
          {moving ? <PauseIcon size={15} weight="fill" /> : <PlayIcon size={15} weight="fill"/>}
        </button>}
        <SoundToggle audio={audio} />
        <FullscreenToggle showLabel />
      </div>
    </>
  );
}

export function SoundToggle({ audio }) {
  return audio.supported && <button type="button" role="switch" aria-checked={audio.enabled}
          data-muted-control="" aria-label="按钮音效" title={audio.enabled ? "关闭按钮音效" : "开启按钮音效"}
          className="orbit-sound" onClick={audio.toggle}>
          <span aria-hidden="true" className="sound-bars">
            {[7,15,22,12,17,8].map((h,i) => <i key={i} style={{ height: h, animationDelay: `-${i * .27}s` }}/>)}
          </span>
          <span>音效</span>
        </button>;
}
