// Sparse 2-degree lattice, sampled from the film's equirectangular Blue Marble
// intensity field. Encodes land dots only, no political boundaries or sites.
import { readFileSync, writeFileSync } from "node:fs";
const map = readFileSync(new URL("./maps/terrain", import.meta.url));
const width = map.readInt32LE(0), height = map.readInt32LE(4);
const rows = [];
for (let north = 83; north >= -59; north -= 2) {
  let row = "";
  for (let east = -179; east < 180; east += 2) {
    const x = Math.floor((180 + east) * width / 360);
    const y = Math.floor((90 - north) * height / 180);
    let sum = 0;
    for (let i = -10; i <= 10; i += 5) {
      for (let j = -10; j <= 10; j += 5) sum += map[8 + x + i + (y + j) * width];
    }
    const value = sum / 25;
    row += value < 21 ? " " : value < 33 ? "1" : value < 66 ? "2" : "3";
  }
  rows.push(row.trimEnd());
}
writeFileSync(new URL("../frontend/src/landDots.json", import.meta.url), JSON.stringify(rows, null, 2) + "\n");
