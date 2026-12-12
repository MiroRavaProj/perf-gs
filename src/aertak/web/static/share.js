import { openViewer } from "./viewer.js";

const here = location.pathname.replace(/\/$/, "");
openViewer(document.getElementById("viewer"), async () => {
  const reply = await fetch(here + "/view");
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(data.detail || "This link does not work");
  document.title = data.project + " - " + data.name;
  return data;
});
