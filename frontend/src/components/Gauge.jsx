// Semicircular gauge. With a `rating` ({score, outOf, tier}) it shows a
// speechocean762-style accuracy such as 9.2/10; otherwise it falls back to the
// alignment similarity (0..1) as a percentage.
// With a rating, the color comes from the server's tier (the same tier that
// drives the accent card) rather than being re-derived from the number here.
const TIER_COLOR = {
  'near-native': 'var(--olive)',
  moderate: 'var(--rust)',
  'strong-accent': 'var(--saddle)',
};

export default function Gauge({ score, rating }) {
  const frac = rating ? rating.score / (rating.outOf || 10) : score;
  const color = rating
    ? TIER_COLOR[rating.tier] ?? 'var(--rust)'
    : frac >= 0.9 ? 'var(--olive)' : frac >= 0.7 ? 'var(--rust)' : 'var(--saddle)';
  const label = rating
    ? `Predicted pronunciation accuracy ${rating.score.toFixed(1)} out of ${rating.outOf}, ${rating.tier}`
    : `Overall score ${Math.round(score * 100)} percent`;
  const fill = Math.max(0, Math.min(1, frac)) * 100;
  return (
    <>
    <div className="gauge" role="img" aria-label={label}>
      <svg viewBox="0 0 200 112" className="gauge-svg">
        <path
          d="M 14 100 A 86 86 0 0 1 186 100"
          fill="none"
          stroke="var(--sand)"
          strokeWidth="16"
          strokeLinecap="round"
        />
        <path
          d="M 14 100 A 86 86 0 0 1 186 100"
          fill="none"
          stroke={color}
          strokeWidth="16"
          strokeLinecap="round"
          pathLength="100"
          strokeDasharray={`${fill} 100`}
          className="gauge-arc"
        />
      </svg>
      <div className="gauge-number" style={{ color }}>
        {rating ? rating.score.toFixed(1) : Math.round(score * 100)}
        <span className="gauge-pct">{rating ? `/${rating.outOf}` : '%'}</span>
      </div>
    </div>
    {rating && <div className="gauge-tier" style={{ color }}>{rating.tier}</div>}
    </>
  );
}
