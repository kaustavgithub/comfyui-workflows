// Story Reel Media: a button that uploads photos and clips into
// input/story_reel/<folder>/ in 32 MB pieces (ComfyUI's own upload takes at
// most 100 MB a request; a phone's 4K clip is more). Server side:
// /storyreel/upload in __init__.py.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const CHUNK = 32 * 1024 * 1024;
const ACCEPT = "image/*,video/*,.heic,.heif,.mov,.mp4,.m4v,.mkv,.webm";

function today() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

async function uploadFile(file, folder, onProgress) {
  let offset = 0;
  let last = null;
  do {
    const piece = file.slice(offset, offset + CHUNK);
    const q = new URLSearchParams({ folder, name: file.name, offset: String(offset), total: String(file.size) });
    const r = await api.fetchApi(`/storyreel/upload?${q}`, {
      method: "POST", body: piece, headers: { "Content-Type": "application/octet-stream" },
    });
    last = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(last.error || `${file.name}: HTTP ${r.status}`);
    offset += piece.size;
    onProgress(offset);
  } while (offset < file.size);
  return last;
}

app.registerExtension({
  name: "storyreel.upload",
  async nodeCreated(node) {
    if (node.comfyClass !== "StoryReelMedia") return;
    const folderW = node.widgets.find((w) => w.name === "folder");
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.accept = ACCEPT;
    input.style.display = "none";
    document.body.appendChild(input);
    const label = "upload photos and clips";
    const button = node.addWidget("button", label, null, () => input.click());
    button.serialize = false;
    const onRemoved = node.onRemoved;
    node.onRemoved = function () {
      input.remove();
      return onRemoved?.apply(this, arguments);
    };

    input.onchange = async () => {
      const files = [...input.files];
      input.value = "";
      if (!files.length) return;
      const current = folderW.value && !String(folderW.value).startsWith("(") ? folderW.value : today();
      const folder = prompt(`Upload ${files.length} file(s) into input/story_reel/<folder>. Folder name:`, current);
      if (!folder) return;
      const total = files.reduce((n, f) => n + f.size, 0);
      let done = 0;
      const failed = [];
      let saved = folder;
      for (const [i, file] of files.entries()) {
        try {
          const r = await uploadFile(file, folder, (sent) => {
            button.name = `uploading ${i + 1}/${files.length}: ${Math.round((100 * (done + sent)) / total)} %`;
            node.setDirtyCanvas(true, true);
          });
          saved = r.folder || saved;
        } catch (e) {
          failed.push(`${file.name}: ${e.message}`);
        }
        done += file.size;
      }
      button.name = label;
      const values = folderW.options.values;
      if (!values.includes(saved)) values.unshift(saved);
      const empty = values.findIndex((v) => String(v).startsWith("("));
      if (empty >= 0) values.splice(empty, 1);
      folderW.value = saved;
      folderW.callback?.(saved);
      node.setDirtyCanvas(true, true);
      if (failed.length) alert(`Some files were not uploaded:\n${failed.join("\n")}`);
    };
  },
});
