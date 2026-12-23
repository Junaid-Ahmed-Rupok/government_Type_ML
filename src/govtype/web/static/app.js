"use strict";

const form = document.getElementById("profile");
const $ = (id) => document.getElementById(id);
const presets = [...document.querySelectorAll("[data-preset]")];
let latest = 0;
let timer;

const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

function readProfile() {
  const profile = {};
  for (const input of form.elements) {
    if (input.name) profile[input.name] = input.type === "number" ? input.valueAsNumber : input.value;
  }
  return profile;
}

function explain({ plausible, probabilities, most_likely: lead }) {
  if (plausible.length === 1) {
    return `Nothing else is plausible at the 90% level.`;
  }
  const others = plausible.filter((name) => name !== lead);
  const list = others.length > 1 ? `${others.slice(0, -1).join(", ")} and ${others.at(-1)}` : others[0];
  const share = Math.round(probabilities[lead] * 100);
  return `${share}% sure. ${list} can't be ruled out at the 90% level.`;
}

function render(result) {
  $("verdict").textContent = result.most_likely;
  $("summary").textContent = explain(result);
  $("why").textContent = `What drove ${result.most_likely}`;
  $("bars").replaceChildren(...Object.entries(result.probabilities).map(([name, p]) => {
    const row = el("li", result.plausible.includes(name) ? "in" : "");
    const track = el("span", "track");
    const fill = el("span", "fill");
    fill.style.width = `${p * 100}%`;
    track.append(fill);
    row.append(el("span", "", name), track, el("span", "", p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`));
    return row;
  }));
  $("drivers").replaceChildren(...result.drivers.map(({ label, contribution }) => {
    const row = el("li", contribution >= 0 ? "up" : "down");
    const sign = contribution >= 0 ? "+" : "−";
    row.append(el("span", "", label), el("span", "", sign + Math.abs(contribution).toFixed(2)));
    return row;
  }));
}

function fail(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

async function predict() {
  if (!form.checkValidity()) return fail("Some values are missing or out of range.");
  const ticket = ++latest;
  try {
    const response = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readProfile()),
    });
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    const result = await response.json();
    if (ticket !== latest) return; // A newer request is on its way.
    fail("");
    render(result);
  } catch (error) {
    if (ticket === latest) fail(`Could not get a prediction: ${error.message}.`);
  }
}

form.addEventListener("submit", (event) => event.preventDefault());
form.addEventListener("input", ({ target }) => {
  if (target.dataset.for) $(target.dataset.for).value = Number(target.valueAsNumber.toFixed(2));
  const slider = form.querySelector(`[data-for="${target.name}"]`);
  if (slider) slider.value = target.value;
  presets.forEach((b) => b.setAttribute("aria-pressed", "false"));
  clearTimeout(timer);
  timer = setTimeout(predict, 60);
});

for (const button of presets) {
  button.addEventListener("click", async () => {
    const response = await fetch("/api/v1/profiles").catch(() => null);
    if (!response?.ok) return fail("Could not load the typical profile.");
    const profile = (await response.json())[button.dataset.preset];
    for (const [name, value] of Object.entries(profile)) {
      $(name).value = value;
      const slider = form.querySelector(`[data-for="${name}"]`);
      if (slider) slider.value = value;
    }
    presets.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
    predict();
  });
}

predict();
