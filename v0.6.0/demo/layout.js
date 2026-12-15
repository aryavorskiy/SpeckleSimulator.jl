const HEADER = '';
const LAYOUT = ["A S"];
document.head.insertAdjacentHTML("beforeend", `<style>
    body { overflow: hidden; }
    #main { grid-template-columns: auto auto !important; justify-content: center; align-items: center; }
    .widget-group label { color: #333 !important; font-size: 16px; }
    .widget-group input[type="range"] { accent-color: #4063D8 !important; filter: none; }
</style>`);
