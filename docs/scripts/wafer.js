(() => {
  const THEME_KEY = "moonggml_theme_mode";
  const TZ_KEY = "moonggml_tz";
  const LANG_KEY = "moonggml_lang";
  const MODES = ["system", "light", "dark", "scheduled"];
  const LABELS = {
    en: { system: "Auto", light: "Quartz", dark: "Silicon", scheduled: "Timed" },
    zh: { system: "随系统", light: "熔融石英", dark: "镜面硅", scheduled: "定时" },
  };
  const root = document.documentElement;

  const read = (key) => {
    try {
      return sessionStorage.getItem(key);
    } catch (_) {
      return null;
    }
  };
  const write = (key, value) => {
    try {
      sessionStorage.setItem(key, value);
    } catch (_) {}
  };

  function defaultZone() {
    try {
      return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
    } catch (_) {
      return "UTC";
    }
  }

  function hourIn(zone) {
    try {
      const parts = new Intl.DateTimeFormat("en-GB", {
        hour: "numeric",
        hour12: false,
        timeZone: zone,
      }).formatToParts(new Date());
      const hour = parts.find((part) => part.type === "hour");
      return hour ? Number(hour.value) % 24 : new Date().getHours();
    } catch (_) {
      return new Date().getHours();
    }
  }

  function resolve(mode, zone) {
    if (mode === "light" || mode === "dark") return mode;
    if (mode === "scheduled") {
      const hour = hourIn(zone);
      return hour >= 7 && hour < 19 ? "light" : "dark";
    }
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function paintTheme(mode) {
    const zone = read(TZ_KEY) || defaultZone();
    root.dataset.themeMode = mode;
    root.dataset.resolvedTheme = resolve(mode, zone);
    document.querySelectorAll("[data-theme-opt]").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.themeOpt === mode));
    });
    const label = document.getElementById("theme-label");
    if (label) {
      const lang = root.dataset.lang === "zh" ? "zh" : "en";
      label.textContent = LABELS[lang][mode] || LABELS.en.system;
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute("content", root.dataset.resolvedTheme === "dark" ? "#05070b" : "#efece5");
    }
  }

  function paintLang(lang) {
    root.dataset.lang = lang;
    root.lang = lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-en][data-zh]").forEach((node) => {
      node.textContent = lang === "zh" ? node.dataset.zh : node.dataset.en;
    });
    document.querySelectorAll("[data-ph-en][data-ph-zh]").forEach((node) => {
      node.setAttribute("placeholder", lang === "zh" ? node.dataset.phZh : node.dataset.phEn);
    });
    const toggle = document.getElementById("lang-toggle");
    if (toggle) toggle.textContent = lang === "zh" ? "EN" : "中文";
    const rail = document.getElementById("rail");
    if (rail) rail.setAttribute("aria-label", lang === "zh" ? "页面滚动" : "Page scroll");
    paintTheme(root.dataset.themeMode || "system");
  }

  function detectLang() {
    const saved = read(LANG_KEY);
    if (saved === "zh" || saved === "en") return saved;
    const first = String(
      (navigator.languages && navigator.languages[0]) || navigator.language || ""
    ).toLowerCase();
    if (first.startsWith("zh")) return "zh";
    if (first.startsWith("en")) return "en";
    return "en";
  }

  const params = new URLSearchParams(window.location.search);
  const initialMode = params.get("theme") || read(THEME_KEY) || "system";
  const initialLang = params.get("lang") || detectLang();
  root.dataset.themeMode = initialMode;
  root.dataset.resolvedTheme = resolve(initialMode, read(TZ_KEY) || defaultZone());
  root.dataset.lang = initialLang;

  const RAIL_INSET = 4;
  const CALM = window.matchMedia("(prefers-reduced-motion: reduce)");

  function railParts() {
    const rail = document.querySelector(".rail-r");
    if (!rail) return null;
    const stage = rail.querySelector(".rail-stage");
    const pad = rail.querySelector(".rail-pad");
    if (!stage || !pad) return null;
    return { rail, stage, pad };
  }

  const railMax = () =>
    Math.max(0, document.documentElement.scrollHeight - window.innerHeight);

  /* The sticky lead frame covers the head of the gutter, so the track starts
     under it rather than behind it. */
  function railTop() {
    const head = document.querySelector(".leadframe");
    return head ? head.offsetHeight : 0;
  }

  function railTravel(padHeight) {
    const parts = railParts();
    if (!parts) return 0;
    return Math.max(
      0,
      parts.stage.clientHeight - padHeight - RAIL_INSET * 2,
    );
  }

  let railFrame = 0;

  function paintRail() {
    const parts = railParts();
    if (!parts) return;
    const max = railMax();
    const share = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    const travel = railTravel(parts.pad.offsetHeight);
    parts.pad.style.transform = `translateY(${(share * travel).toFixed(1)}px)`;
    const percent = Math.round(share * 100);
    parts.rail.setAttribute("aria-valuenow", String(percent));
    parts.rail.setAttribute("aria-valuetext", `${percent} percent`);
    const readout = document.getElementById("rail-read");
    if (readout) {
      readout.textContent = `${String(percent).padStart(3, "0")} / 100`;
    }
  }

  function markScroll() {
    if (railFrame) return;
    railFrame = window.requestAnimationFrame(() => {
      railFrame = 0;
      paintRail();
    });
  }

  /* The rail is the page scrollbar: press the stage and drag it, or press the
     scale to jump there and keep dragging. Keys work while it holds focus. */
  function initRail() {
    const parts = railParts();
    if (!parts) return;
    const { rail, pad } = parts;
    let grab = 0;
    let dragging = false;

    const localY = (event) => event.clientY - rail.getBoundingClientRect().top;

    const thumbTop = () => {
      const max = railMax();
      const share = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      return railTop() + RAIL_INSET + share * railTravel(pad.offsetHeight);
    };

    const shareFrom = (y) => {
      const travel = railTravel(pad.offsetHeight);
      const offset = y - railTop() - grab - RAIL_INSET;
      return travel > 0 ? Math.min(1, Math.max(0, offset / travel)) : 0;
    };

    const scrollToShare = (share, smooth) => {
      window.scrollTo({
        top: Math.min(1, Math.max(0, share)) * railMax(),
        behavior: smooth && !CALM.matches ? "smooth" : "auto",
      });
    };

    rail.addEventListener("pointerdown", (event) => {
      if (event.pointerType === "mouse" && event.button !== 0) return;
      const y = localY(event);
      const top = thumbTop();
      const height = pad.offsetHeight;
      grab = y >= top && y <= top + height ? y - top : height / 2;
      dragging = true;
      rail.classList.add("is-dragging");
      scrollToShare(shareFrom(y), false);
      paintRail();
      try {
        rail.setPointerCapture(event.pointerId);
      } catch (_) {}
      rail.focus({ preventScroll: true });
      event.preventDefault();
    });

    rail.addEventListener("pointermove", (event) => {
      if (!dragging) return;
      scrollToShare(shareFrom(localY(event)), false);
      paintRail();
      event.preventDefault();
    });

    const stop = (event) => {
      if (!dragging) return;
      dragging = false;
      rail.classList.remove("is-dragging");
      try {
        rail.releasePointerCapture(event.pointerId);
      } catch (_) {}
    };
    rail.addEventListener("pointerup", stop);
    rail.addEventListener("pointercancel", stop);

    rail.addEventListener("keydown", (event) => {
      const page = window.innerHeight * 0.9;
      if (event.key === "Home") {
        event.preventDefault();
        window.scrollTo({ top: 0, behavior: CALM.matches ? "auto" : "smooth" });
        return;
      }
      if (event.key === "End") {
        event.preventDefault();
        window.scrollTo({ top: railMax(), behavior: CALM.matches ? "auto" : "smooth" });
        return;
      }
      const step = {
        ArrowUp: -48,
        ArrowDown: 48,
        PageUp: -page,
        PageDown: page,
      }[event.key];
      if (step === undefined) return;
      event.preventDefault();
      window.scrollBy({ top: step, behavior: CALM.matches ? "auto" : "smooth" });
    });
  }

  function measureRail() {
    const parts = railParts();
    if (!parts) return;
    parts.rail.style.setProperty("--rail-top", `${railTop()}px`);
    paintRail();
  }

  window.addEventListener("DOMContentLoaded", () => {
    initRail();
    measureRail();
  });

  document.addEventListener("DOMContentLoaded", () => {
    const zoneSelect = document.getElementById("tz");
    if (zoneSelect) {
      const current = read(TZ_KEY) || defaultZone();
      const zones = [
        current,
        "UTC",
        "Asia/Shanghai",
        "Asia/Tokyo",
        "Europe/Berlin",
        "Europe/London",
        "America/New_York",
        "America/Los_Angeles",
      ].filter((zone, index, all) => zone && all.indexOf(zone) === index);
      zoneSelect.innerHTML = zones
        .map((zone) => `<option value="${zone}">${zone}</option>`)
        .join("");
      zoneSelect.value = current;
      zoneSelect.addEventListener("change", () => {
        write(TZ_KEY, zoneSelect.value);
        paintTheme(root.dataset.themeMode || "system");
      });
    }

    const trigger = document.getElementById("theme-trigger");
    const pop = document.getElementById("theme-pop");
    if (trigger && pop) {
      const setOpen = (open) => {
        pop.classList.toggle("is-open", open);
        trigger.setAttribute("aria-expanded", String(open));
      };
      trigger.addEventListener("click", (event) => {
        event.stopPropagation();
        setOpen(!pop.classList.contains("is-open"));
      });
      document.addEventListener("click", (event) => {
        if (!pop.contains(event.target) && event.target !== trigger) setOpen(false);
      });
      document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") setOpen(false);
      });
    }

    document.querySelectorAll("[data-theme-opt]").forEach((button) => {
      button.addEventListener("click", () => {
        const mode = MODES.indexOf(button.dataset.themeOpt) >= 0 ? button.dataset.themeOpt : "system";
        write(THEME_KEY, mode);
        paintTheme(mode);
      });
    });

    const langToggle = document.getElementById("lang-toggle");
    if (langToggle) {
      langToggle.addEventListener("click", () => {
        const next = root.dataset.lang === "zh" ? "en" : "zh";
        write(LANG_KEY, next);
        paintLang(next);
      });
    }

    if (window.matchMedia) {
      window
        .matchMedia("(prefers-color-scheme: dark)")
        .addEventListener("change", () => {
          if ((root.dataset.themeMode || "system") === "system") paintTheme("system");
        });
    }

    document.querySelectorAll("[data-copy]").forEach((button) => {
      button.addEventListener("click", async () => {
        const source = document.querySelector(button.dataset.copy);
        if (!source) return;
        const text = source.textContent.trim();
        const done = () => {
          const was = button.textContent;
          button.textContent = root.dataset.lang === "zh" ? "已复制" : "Copied";
          setTimeout(() => {
            button.textContent = was;
          }, 1100);
        };
        try {
          await navigator.clipboard.writeText(text);
          done();
        } catch (_) {
          const area = document.createElement("textarea");
          area.value = text;
          area.setAttribute("readonly", "");
          area.style.position = "fixed";
          area.style.opacity = "0";
          document.body.appendChild(area);
          area.select();
          const ok = document.execCommand && document.execCommand("copy");
          document.body.removeChild(area);
          if (ok) done();
        }
      });
    });

    paintLang(initialLang);
    paintTheme(initialMode);
    markScroll();

    const search = document.getElementById("api-search");
    if (search) {
      const count = document.getElementById("api-count");
      const total = document.querySelectorAll(".pkg .decl").length;
      search.addEventListener("input", () => {
        const query = search.value.trim().toLowerCase();
        let shown = 0;
        document.querySelectorAll(".pkg").forEach((pkg) => {
          let live = 0;
          pkg.querySelectorAll(".decl").forEach((decl) => {
            const hit = !query || decl.textContent.toLowerCase().includes(query);
            decl.hidden = !hit;
            if (hit) live += 1;
          });
          pkg.hidden = live === 0;
          shown += live;
        });
        if (count) {
          count.textContent = query ? `${shown} / ${total} declarations` : `${total} declarations`;
        }
      });
    }

    const steps = Array.from(document.querySelectorAll(".step[id]"));
    if (steps.length && "IntersectionObserver" in window) {
      const links = new Map(
        Array.from(document.querySelectorAll(".toc a")).map((link) => [
          link.getAttribute("href").slice(1),
          link,
        ])
      );
      const seen = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            const link = links.get(entry.target.id);
            if (!link) return;
            if (entry.isIntersecting) {
              links.forEach((other) => other.removeAttribute("aria-current"));
              link.setAttribute("aria-current", "true");
            }
          });
        },
        { rootMargin: "-20% 0px -70% 0px" }
      );
      steps.forEach((step) => seen.observe(step));
    }
  });

  window.addEventListener("scroll", markScroll, { passive: true });
  window.addEventListener("resize", measureRail, { passive: true });

  document.addEventListener("dragstart", (event) => {
    if (!(event.target && event.target.closest && event.target.closest("[draggable='true']"))) {
      event.preventDefault();
    }
  });

  document.addEventListener("keydown", (event) => {
    const selectAll =
      (event.ctrlKey || event.metaKey) &&
      !event.altKey &&
      !event.shiftKey &&
      String(event.key).toLowerCase() === "a";
    if (!selectAll) return;
    const target = event.target;
    if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) {
      return;
    }
    const selection = window.getSelection && window.getSelection();
    const anchor =
      selection && selection.anchorNode
        ? selection.anchorNode.nodeType === 1
          ? selection.anchorNode
          : selection.anchorNode.parentElement
        : null;
    const code = anchor && anchor.closest ? anchor.closest("pre") : null;
    if (code && selection && !selection.isCollapsed) {
      event.preventDefault();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      return;
    }
    event.preventDefault();
  });
})();
