const slides = [...document.querySelectorAll("[data-slide]")];
const presentButton = document.querySelector("#presentButton");
const controls = document.querySelector("#presentationControls");
const counter = document.querySelector("#slideCounter");
let currentSlide = 0;

function showSlide(index) {
  currentSlide = Math.max(0, Math.min(slides.length - 1, index));
  slides[currentSlide].scrollIntoView({ behavior: "smooth", block: "start" });
  counter.textContent = `${currentSlide + 1} / ${slides.length}`;
}

function enterPresentation() {
  document.body.classList.add("presenting");
  controls.hidden = false;
  showSlide(0);
}

function exitPresentation() {
  document.body.classList.remove("presenting");
  controls.hidden = true;
}

presentButton.addEventListener("click", enterPresentation);
document.querySelector("#previousSlide").addEventListener("click", () => showSlide(currentSlide - 1));
document.querySelector("#nextSlide").addEventListener("click", () => showSlide(currentSlide + 1));
document.querySelector("#exitPresentation").addEventListener("click", exitPresentation);

document.addEventListener("keydown", (event) => {
  if (!document.body.classList.contains("presenting")) return;
  if (["ArrowRight", "PageDown", " "].includes(event.key)) { event.preventDefault(); showSlide(currentSlide + 1); }
  if (["ArrowLeft", "PageUp"].includes(event.key)) { event.preventDefault(); showSlide(currentSlide - 1); }
  if (event.key === "Escape") exitPresentation();
});

