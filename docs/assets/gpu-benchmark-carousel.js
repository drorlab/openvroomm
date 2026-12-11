"use strict";

const carousel = document.querySelector("[data-benchmark-carousel]");
const plot = carousel.querySelector(".benchmark-slides");
const slides = Array.from(plot.querySelectorAll("[data-slide]"));
const dots = Array.from(carousel.querySelectorAll("[data-slide-dot]"));
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let active = 0;
let rotation;

function showSlide(index) {
  active = index;
  slides.forEach((slide, position) => {
    const shown = position === active;
    slide.setAttribute("aria-hidden", String(!shown));
    slide.inert = !shown;
    dots[position].setAttribute("aria-pressed", String(shown));
  });
}

function scheduleRotation() {
  window.clearTimeout(rotation);
  if (reducedMotion.matches || document.hidden || plot.matches(":hover")) return;

  rotation = window.setTimeout(() => {
    showSlide((active + 1) % slides.length);
    scheduleRotation();
  }, 6000);
}

slides.forEach(slide => { slide.hidden = false; });
dots.forEach((dot, index) => {
  dot.addEventListener("click", () => {
    showSlide(index);
    scheduleRotation();
  });
});
dots[0].parentElement.hidden = false;

plot.addEventListener("pointerenter", scheduleRotation);
plot.addEventListener("pointerleave", scheduleRotation);
reducedMotion.addEventListener("change", scheduleRotation);
document.addEventListener("visibilitychange", scheduleRotation);
scheduleRotation();
