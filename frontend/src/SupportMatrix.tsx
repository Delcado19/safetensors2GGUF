import { useEffect, useRef, useState } from "react";
import { formatName } from "./FormatSelect";
import {
  ArrowRight,
  CheckCircle2,
  CircleArrowUp,
  CircleHelp,
  TriangleAlert,
  XCircle,
} from "lucide-react";

type Level = "verified" | "caution" | "bad" | "unknown" | "pending" | "oversize";
type Kind = "diffusion" | "text_encoder";
type Row = {
  id: string;
  display_name: string;
  arch?: string;
  family?: string;
  precision_profile?: string;
} & Record<string, string | null | undefined>;
type Matrix = Record<Kind, { formats: string[]; rows: Row[] }>;
const levels = {
  pending: {
    label: "Integration pending",
    note: "Local integration or validation is pending. This is not a claim that the format is fundamentally unsupported.",
  },
  verified: {
    label: "Verified",
    icon: CheckCircle2,
    note: "The project classifies this combination as supported based on tests or implementation reasoning. It does not cover every model release, quantization level or runtime configuration.",
  },
  caution: {
    label: "Visual drift",
    icon: TriangleAlert,
    note: "Project render tests found visible but tolerable deviations from the baseline. Compare results in your own workflow.",
  },
  bad: {
    label: "Failed / Not supported",
    icon: XCircle,
    note: "The project records a tooling limitation or failed render evidence for this combination. Choose a supported alternative.",
  },
  unknown: {
    label: "Untested",
    icon: CircleHelp,
    note: "No confirmed project render evidence for this combination. This is neither a success nor a failure claim.",
  },
  oversize: {
    label: "Larger than source",
    icon: CircleArrowUp,
    note: "The planned or actual export exceeds its source size.",
  },
};
const visibleLevels = ["verified", "caution", "bad", "unknown", "oversize"] as const;
const label = formatName;
const cellLevel = (row: Row, format: string): Level =>
  row[format + "__oversize"] === "true" ? "oversize" :
    row[format + "__pending"] === "true" ? "pending" : (row[format] as Level);
const cellLabel = (row: Row, format: string) =>
  row[format + "__label"] || levels[cellLevel(row, format)].label;
function headerLines(key: string) {
  if (key.endsWith("_MIXED"))
    return [label(key.replace(/_MIXED$/, "")), "mixed precision"];
  if (key === "INT8") return ["INT8", "+ConvRot"];
  if (key === "FP8") return ["FP8", "(E4M3)"];
  return [label(key)];
}

export function SupportMatrix({
  api,
  busy,
  choose,
}: {
  api: <T>(path: string, body?: unknown, signal?: AbortSignal) => Promise<T>;
  busy: boolean;
  choose: (
    kind: Kind,
    format: string,
    name: string,
    classification: string,
    profile?: string,
    suggestedFormat?: string,
  ) => void;
}) {
  const [matrix, setMatrix] = useState<Matrix>();
  const [error, setError] = useState("");
  const [kind, setKind] = useState<Kind>("diffusion");
  const [query, setQuery] = useState("");
  const [diffusionModel, setDiffusionModel] = useState("");
  const [filter, setFilter] = useState<Level | "all">("all");
  const [selected, setSelected] = useState<{ row: Row; format: string }>();
  const detailRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!selected) return;
    // Selecting a cell must reveal its evidence without traversing the entire table.
    detailRef.current?.focus({ preventScroll: true });
    detailRef.current?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }, [selected]);
  useEffect(() => {
    const controller = new AbortController();
    api<Matrix>("support", undefined, controller.signal)
      .then(setMatrix)
      .catch((reason) => {
        if (!controller.signal.aborted) setError(reason.message);
      });
    return () => controller.abort();
    // Fetch once per mounted guide. Polling job updates must not refetch the matrix.
  }, []);
  const data = matrix?.[kind];
  const diffusionModels = [...new Set(
    matrix?.text_encoder.rows.flatMap((row) => row.diffusion_models?.split(" | ") || []).filter(Boolean),
  )].sort((a, b) => a.localeCompare(b));
  const rows =
    data?.rows.filter(
      (row) =>
        `${row.display_name} ${row.arch || row.family} ${row.diffusion_models || ""}`
          .toLowerCase()
          .includes(query.trim().toLowerCase()) &&
        (kind !== "text_encoder" || !diffusionModel || row.diffusion_models?.split(" | ").includes(diffusionModel)) &&
        (filter === "all" ||
          data.formats.some((format) => cellLevel(row, format) === filter)),
    ) || [];
  const level = selected ? cellLevel(selected.row, selected.format) : undefined;
  return (
    <section className="support-panel" aria-labelledby="support-title">
      <div className="panel-heading">
        <h2 id="support-title">Compatibility, in view.</h2>
        <span className="tiny-label">PROJECT EVIDENCE</span>
      </div>
      <p className="preview-note">
        Shared classifications from the project’s support registry. Verified
        includes render tests and implementation reasoning; it is not a
        guarantee for every release. Select a cell for details.
      </p>
      <div className={kind === "text_encoder" ? "support-filters encoder-filters" : "support-filters"}>
        <div>
          <label className="field-label" htmlFor="support-kind">
            Model category
          </label>
          <select
            id="support-kind"
            value={kind}
            onChange={(event) => {
              setKind(event.target.value as Kind);
              setSelected(undefined);
            }}
          >
            <option value="diffusion">Diffusion models</option>
            <option value="text_encoder">Text encoders</option>
          </select>
        </div>
        {kind === "text_encoder" && (
          <div>
            <label className="field-label" htmlFor="support-diffusion-model">Diffusion model</label>
            <select
              id="support-diffusion-model"
              value={diffusionModel}
              onChange={(event) => {
                setDiffusionModel(event.target.value);
                setSelected(undefined);
              }}
            >
              <option value="">All diffusion models</option>
              {diffusionModels.map((name) => <option key={name}>{name}</option>)}
            </select>
          </div>
        )}
        <div>
          <label className="field-label" htmlFor="support-search">
            Find a model
          </label>
          <input
            id="support-search"
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Model name or architecture"
          />
        </div>
        <div>
          <label className="field-label" htmlFor="support-filter">
            Evidence filter
          </label>
          <select
            id="support-filter"
            value={filter}
            onChange={(event) => setFilter(event.target.value as typeof filter)}
          >
            <option value="all">All classifications</option>
            {visibleLevels.map((key) => (
              <option key={key} value={key}>
                {levels[key].label}
              </option>
            ))}
          </select>
        </div>
      </div>
      {selected && level && (
        <div
          ref={detailRef}
          className="support-detail"
          tabIndex={-1}
          role="region"
          aria-labelledby="support-detail-context support-detail-title support-detail-classification"
          aria-describedby="support-detail-reason"
        >
          <span id="support-detail-context" className="sr-only">Selected compatibility details</span>
          <span id="support-detail-classification" className={"support-level " + level}>
            {cellLabel(selected.row, selected.format)} ·{" "}
            {label(selected.format)}
          </span>
          <h3 id="support-detail-title">{selected.row.display_name}</h3>
          <p id="support-detail-reason">
            {selected.row[selected.format + "__reason"] || levels[level].note}
          </p>
          {selected.row[selected.format + "__scope"] && (
            <p className="preview-note">{selected.row[selected.format + "__scope"]}</p>
          )}
          {selected.format === "GGUF" && (
            <p className="preview-note">
              GGUF groups multiple precisions. Use format selects {selected.row.GGUF__format || "Q4_K_M"}; this
              cell does not verify every quantization level.
            </p>
          )}
          <p className="preview-note">
            Choose a source matching this model and variant. Selection changes
            form settings; it does not inspect or convert a model.
          </p>
          {level !== "oversize" && selected.row[selected.format + "__selectable"] === "false" && (
            <p className="preview-note">This format is unavailable in the conversion form.</p>
          )}
          <button
            className="primary"
            disabled={busy || level === "bad" || level === "pending" || level === "oversize" || selected.row[selected.format + "__selectable"] === "false"}
            onClick={() =>
              choose(
                kind,
                selected.format,
                selected.row.display_name,
                cellLabel(selected.row, selected.format),
                selected.row.precision_profile,
                selected.row[selected.format + "__format"] || undefined,
              )
            }
          >
            Use format
            <ArrowRight size={16} />
          </button>
        </div>
      )}
      <div className="support-legend">
        {visibleLevels.map((key) => {
          const item = levels[key];
          return (
            <span className={"support-level " + key} key={key}>
              <item.icon size={15} aria-hidden="true" />
              {item.label}
            </span>
          );
        })}
      </div>
      {error && (
        <p className="picker-error" role="alert">
          {error} Reopen the guide to retry.
        </p>
      )}
      {!matrix && !error && <p role="status">Loading compatibility data…</p>}
      {matrix && (
        <>
          <p className="preview-note" role="status">
            {rows.length} models / variants shown. The evidence filter keeps
            rows with at least one matching cell.
          </p>
          <div
            className="support-scroll"
            tabIndex={0}
            role="region"
            aria-label="Compatibility table; scroll horizontally for all formats"
          >
            <table className="support-table" style={{ minWidth: `${13 + data!.formats.length * 6}rem` }}>
              <caption className="sr-only">
                {kind === "diffusion" ? "Diffusion model" : "Text encoder"}{" "}
                compatibility by output format
              </caption>
              <colgroup>
                <col className="support-model-column" />
                {data!.formats.map((format) => <col key={format} />)}
              </colgroup>
              <thead>
                <tr>
                  <th scope="col">{kind === "text_encoder" ? "Text encoder / Used with" : "Model"}</th>
                  {data!.formats.map((format) => (
                    <th scope="col" key={format} aria-label={label(format)}>
                      {headerLines(format).map((line, index) => (
                        <span
                          className={index ? "format-subtitle" : "format-title"}
                          key={line}
                        >
                          {line}
                        </span>
                      ))}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.id} data-model-id={row.id}>
                    <th scope="row">
                      <span className="model-name">{row.encoder_name || row.display_name}</span>
                      {kind === "text_encoder" ? (
                        <small className="model-usage">
                          {row.diffusion_models?.replaceAll(" | ", " · ") || "No specific diffusion model listed"}
                        </small>
                      ) : <small className="model-code">({row.arch})</small>}
                    </th>
                    {data!.formats.map((format) => {
                      const status = cellLevel(row, format);
                      const info = levels[status];
                      return (
                        <td key={format}>
                          <button
                            className={"support-cell " + status}
                            aria-label={`${row.display_name}, ${label(format)}: ${cellLabel(row, format)}`}
                            aria-pressed={
                              selected?.row === row &&
                              selected.format === format
                            }
                            title={cellLabel(row, format)}
                            onClick={() => setSelected({ row, format })}
                          >
                            {"icon" in info && <info.icon size={18} aria-hidden="true" />}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!rows.length && (
            <p className="empty-state">
              No matching models or variants. Try another name or evidence
              filter.
            </p>
          )}
        </>
      )}
      <p className="preview-note">
        Visible drift is model/checkpoint, profile and workflow dependent; it
        does not mean every model or seed changes in the same way. Select a cell
        for the observed details and test scope.
      </p>
      <p className="preview-note">
        Storage savings depend on source dtype and retained tensors. Inspect
        your source for an estimate. NVFP4 has hardware requirements.
      </p>
      <div
        className="support-detail"
        aria-label="INT4 ConvRot runtime requirements"
      >
        <span className="tiny-label">NATIVE W4A4 · MIXED PRECISION</span>
        <h3>INT4 + ConvRot</h3>
        <p>
          See the INT4 + ConvRot column for results by diffusion model and text encoder.
          Conversion requires native ComfyUI convrot_w4a4 support and
          Kitchen TensorCoreConvRotW4A4Layout (tested 0.2.36), NVIDIA SM 7.5+ for native compute.
        </p>
        <p className="preview-note">
          INT8 + ConvRot is already implemented and appears in the INT8
          columns/options above. ConvRot is a rotation method, not a bit width.
        </p>
        <h3>Q4 · Quality / size reference</h3>
        <p>
          We use Q4 as our reference sweet spot for GGUF. Below 4 bits, quality
          tends to degrade more noticeably across language and diffusion models.
          The exact trade-off depends on the model and quantization method.
        </p>
      </div>
    </section>
  );
}
