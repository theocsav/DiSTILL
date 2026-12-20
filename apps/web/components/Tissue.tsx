/**
 * A tissue section drawn as a hexagonal grid of Visium-style spots, coloured by four
 * made-up NMF programs. Decorative; the layout is fixed so it renders the same on the
 * server and in the browser.
 */
type Spot = { x: number; y: number; program: number };

function buildSpots(): Spot[] {
  const spots: Spot[] = [];
  let seed = 7;
  const random = () => {
    seed = (seed * 9301 + 49297) % 233280;
    return seed / 233280;
  };
  for (let row = 0; row < 29; row += 1) {
    for (let col = 0; col < 34; col += 1) {
      const x = 20 + col * 15.6 + (row % 2 ? 7.8 : 0);
      const y = 20 + row * 13.5;
      const dx = (x - 280) / 250;
      const dy = (y - 212) / 168;
      const wobble = 0.12 * Math.sin(x / 37) + 0.1 * Math.cos(y / 29);
      if (dx * dx + dy * dy > 1 + wobble) {
        continue;
      }
      const band = (y + 0.5 * x * Math.sin(x / 140)) / 420;
      let program = band < 0.28 ? 1 : band < 0.5 ? 0 : band < 0.74 ? 2 : 3;
      if (random() < 0.14) {
        program = Math.floor(random() * 4);
      }
      spots.push({ x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, program });
    }
  }
  return spots;
}

const SPOTS = buildSpots();

export default function Tissue({ className = "" }: { className?: string }) {
  return (
    <svg
      className={`tissue ${className}`}
      viewBox="0 0 560 420"
      role="img"
      aria-label="A tissue section drawn as Visium spots, coloured by four NMF programs"
    >
      {SPOTS.map((spot) => (
        <circle key={`${spot.x}-${spot.y}`} cx={spot.x} cy={spot.y} r={7.2} className={`p${spot.program}`} />
      ))}
    </svg>
  );
}
