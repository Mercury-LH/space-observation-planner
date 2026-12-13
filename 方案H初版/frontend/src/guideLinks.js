const repository = "https://github.com/Mercury-LH/space-observation-planner";
const branch = "web-311";
export const guide = {
  source: `${repository}/archive/refs/heads/${branch}.zip`,
  deployment: `${repository}/blob/${branch}/docs/local-planning.md`,
  plugins: `${repository}/blob/${branch}/方案H初版/docs/算法接入模板.md`,
  command: "uv run --frozen --extra api python start_web.py",
  local: "http://127.0.0.1:7311",
};
