import { createElement, FileCode2 } from "lucide";

/** Reuse an unchanged example and open a numbered copy if the user has edited it. */
export function explorer({ catalog, models, add, openExample }) {
  const $ = (id) => document.getElementById(id);
  const dialog = $("explorer");
  function open(base, item) {
    let name = base + ".py";
    let counter = 2;
    while (models.has(name) && models.get(name).getValue() !== item.code)
      name = base + "_" + counter++ + ".py";
    if (!models.has(name)) add(name, item.code);
    dialog.close();
    openExample(name);
  }
  function list() {
    const query = $("filter").value.trim().toLowerCase();
    $("examples").replaceChildren();
    for (const [name, item] of Object.entries(catalog)) {
      if (!(name + " " + item.title).toLowerCase().includes(query)) continue;
      const button = document.createElement("button");
      const label = document.createElement("span");
      const title = document.createElement("small");
      title.textContent = item.title;
      label.append(name, title);
      button.append(createElement(FileCode2), label);
      button.onclick = () => open(name, item);
      $("examples").append(button);
    }
    $("matches").textContent = $("examples").childElementCount;
  }
  $("browse").onclick = () => {
    $("filter").value = "";
    list();
    dialog.showModal();
    if (matchMedia("(pointer: fine)").matches) $("filter").focus();
  };
  $("filter").oninput = list;
  $("close-explorer").onclick = () => dialog.close();
  dialog.onclick = (e) => {
    if (e.target === dialog) dialog.close();
  };
}
