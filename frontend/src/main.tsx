import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  BarChart3,
  Bot,
  Check,
  ChevronDown,
  CircleDot,
  Database,
  FileBarChart,
  FileSpreadsheet,
  FlaskConical,
  GitBranch,
  History,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  Send,
  Settings,
  Sparkles,
  Table2,
  Upload,
  X,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import "./styles.css";

type Profile = {
  rows: number;
  columns: number;
  duplicates: number;
  missing: Record<string, number>;
  types: Record<string, string>;
  clean_rows: number;
};
type Dataset = {
  id: string;
  name: string;
  demo: boolean;
  suggested_target?: string | null;
  suggested_task?: string;
  columns: string[];
  profile: Profile;
  preview: Record<string, string | number | boolean | null>[];
};
type Chart = {
  kind: "histogram" | "category" | "scatter" | "correlation";
  title: string;
  x?: string;
  y?: string;
  data?: { label?: string; value?: number; x?: number; y?: number }[];
  columns?: string[];
  matrix?: (number | null)[][];
  value_label?: string;
};
type Plan = {
  objective: string;
  steps: string[];
  source: string;
  reason: string;
};
type HistoryEntry = {
  id: string;
  name: string;
  created_at: string;
  rows: number;
  target: string | null;
};
type Evidence = Record<string, string | number | boolean | null>;
type ChatReply = {
  answer: string;
  model: string;
  tool: string;
  evidence: Evidence[];
  chart?: Chart;
  verified: boolean;
  trace: string[];
};
type ML = {
  status: string;
  reason?: string;
  task?: string;
  target?: string;
  train_rows?: number;
  test_rows?: number;
  best?: string;
  cv_folds?: number;
  selection_metric?: "r2" | "f1";
  test_metrics?: Record<string, number>;
  baseline_metrics?: Record<string, number>;
  selected_features?: string[];
  excluded_features?: Record<string, string>;
  diagnostics?:
    | { kind: "confusion"; labels: string[]; matrix: number[][] }
    | { kind: "residual"; data: { x: number; y: number }[] };
  models?: {
    model: string;
    r2?: number;
    mae?: number;
    f1?: number;
    accuracy?: number;
    cv_std?: number;
    baseline?: boolean;
  }[];
};
type Analysis = {
  id: string;
  completed: string[];
  profile: Profile;
  statistics: {
    summary: Record<string, Record<string, number | null>>;
    correlations: { left: string; right: string; r: number }[];
    outliers: Record<string, number>;
  };
  charts: Chart[];
  ml: ML;
  report: string;
  ai_status: string;
  plan: Plan;
  saved?: boolean;
  history_error?: string;
};
type Tab =
  | "Overview"
  | "Dataset"
  | "Visualizations"
  | "ML models"
  | "Reports"
  | "AI assistant"
  | "History";
type Options = {
  target: string | null;
  task: string;
  model: string;
  api_key: string;
  use_ai: boolean;
  objective: string;
};
const agents = [
  {
    key: "supervisor",
    title: "Supervisor",
    subtitle: "Validate and orchestrate",
    icon: GitBranch,
  },
  {
    key: "engineer",
    title: "Data engineer",
    subtitle: "Inspect and clean data",
    icon: Database,
  },
  {
    key: "analyst",
    title: "Data analyst",
    subtitle: "Compute statistics",
    icon: Activity,
  },
  {
    key: "visualizer",
    title: "Visualization",
    subtitle: "Build interactive charts",
    icon: BarChart3,
  },
  {
    key: "ml",
    title: "Machine learning",
    subtitle: "Train and compare models",
    icon: FlaskConical,
  },
  {
    key: "reporter",
    title: "Report agent",
    subtitle: "Generate findings",
    icon: FileBarChart,
  },
];
const navigation: { title: Tab; icon: typeof LayoutDashboard }[] = [
  { title: "Overview", icon: LayoutDashboard },
  { title: "Dataset", icon: Table2 },
  { title: "Visualizations", icon: BarChart3 },
  { title: "ML models", icon: FlaskConical },
  { title: "Reports", icon: FileBarChart },
  { title: "AI assistant", icon: Bot },
  { title: "History", icon: History },
];

const format = (value: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(value);
const missingCount = (profile: Profile) =>
  Object.values(profile.missing).reduce((sum, value) => sum + value, 0);

async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(
      typeof error.detail === "string"
        ? error.detail
        : `Request failed (${response.status})`,
    );
  }
  return response.json();
}

function ChartCard({ chart }: { chart: Chart }) {
  return (
    <section className="card chart-card">
      <div className="card-heading">
        <div>
          <h3>{chart.title}</h3>
          <p>
            {chart.kind === "scatter"
              ? "Relationship between two numeric features"
              : chart.kind === "correlation"
                ? "Pearson correlation coefficient"
                : chart.value_label
                  ? "Computed group aggregation"
                  : "Frequency distribution"}
          </p>
        </div>
        <span className="chart-mark">
          <BarChart3 size={17} />
        </span>
      </div>
      {chart.kind === "correlation" ? (
        <div className="matrix-scroll">
          <table className="matrix">
            <thead>
              <tr>
                <th></th>
                {chart.columns?.map((col) => (
                  <th key={col}>{col}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {chart.matrix?.map((row, i) => (
                <tr key={i}>
                  <th>{chart.columns?.[i]}</th>
                  {row.map((r, j) => (
                    <td
                      key={j}
                      style={{
                        background:
                          r === null
                            ? "#f1f5f4"
                            : r >= 0
                              ? `rgba(16, 125, 116, ${Math.abs(r) * 0.75 + 0.06})`
                              : `rgba(218, 114, 87, ${Math.abs(r) * 0.75 + 0.06})`,
                        color:
                          r !== null && Math.abs(r) > 0.7 ? "#fff" : "#243934",
                      }}
                    >
                      {r?.toFixed(2) ?? "—"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="chart-area">
          <ResponsiveContainer width="100%" height="100%">
            {chart.kind === "scatter" ? (
              <ScatterChart
                margin={{ left: -12, right: 12, top: 15, bottom: 12 }}
              >
                <CartesianGrid stroke="#e7eeea" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name={chart.x}
                  tick={{ fill: "#77867e", fontSize: 11 }}
                  tickLine={false}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name={chart.y}
                  tick={{ fill: "#77867e", fontSize: 11 }}
                  tickLine={false}
                />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter
                  data={chart.data}
                  fill="#188b7a"
                  fillOpacity={0.75}
                  isAnimationActive={false}
                />
              </ScatterChart>
            ) : (
              <BarChart
                data={chart.data}
                margin={{ left: -18, right: 5, top: 15, bottom: 12 }}
              >
                <CartesianGrid
                  vertical={false}
                  stroke="#e7eeea"
                  strokeDasharray="3 3"
                />
                <XAxis
                  dataKey="label"
                  tick={{ fill: "#77867e", fontSize: 10 }}
                  tickLine={false}
                  minTickGap={12}
                />
                <YAxis
                  tick={{ fill: "#77867e", fontSize: 11 }}
                  tickLine={false}
                />
                <Tooltip cursor={{ fill: "#e8f3f0" }} />
                <Bar
                  dataKey="value"
                  name={chart.value_label || "Count"}
                  fill="#288f7f"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            )}
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}

function DatasetTable({ dataset }: { dataset: Dataset }) {
  return (
    <section className="card table-card">
      <div className="card-heading">
        <div>
          <h3>Dataset preview</h3>
          <p>
            First {dataset.preview.length} records · {dataset.columns.length}{" "}
            columns
          </p>
        </div>
        <a
          className="button secondary compact"
          href={`/api/datasets/${dataset.id}/download`}
        >
          <ArrowDownToLine size={15} /> CSV
        </a>
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>#</th>
              {dataset.columns.map((column) => (
                <th key={column}>{column}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {dataset.preview.map((row, i) => (
              <tr key={i}>
                <td className="row-number">{i + 1}</td>
                {dataset.columns.map((column) => (
                  <td key={column}>
                    {row[column] === null || row[column] === undefined ? (
                      <span className="null">null</span>
                    ) : (
                      String(row[column])
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Markdown({ value }: { value: string }) {
  const inline = (line: string) =>
    line
      .split(/(\*\*[^*]+\*\*|`[^`]+`)/g)
      .map((text, i) =>
        text.startsWith("**") ? (
          <strong key={i}>{text.slice(2, -2)}</strong>
        ) : text.startsWith("`") ? (
          <code key={i}>{text.slice(1, -1)}</code>
        ) : (
          text
        ),
      );
  return (
    <div className="markdown">
      {value
        .split("\n")
        .filter((line) => line.trim())
        .map((line, i) =>
          line.startsWith("# ") ? (
            <h2 key={i}>{inline(line.slice(2))}</h2>
          ) : line.startsWith("## ") ? (
            <h3 key={i}>{inline(line.slice(3))}</h3>
          ) : line.startsWith("### ") ? (
            <h4 key={i}>{inline(line.slice(4))}</h4>
          ) : line.startsWith("- ") ? (
            <p className="bullet" key={i}>
              • {inline(line.slice(2))}
            </p>
          ) : (
            <p key={i}>{inline(line)}</p>
          ),
        )}
    </div>
  );
}

function EvidenceTable({ rows }: { rows: Evidence[] }) {
  if (!rows.length) return null;
  const columns = Object.keys(rows[0]);
  return (
    <div className="table-scroll evidence-table">
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>{column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {columns.map((column) => (
                <td key={column}>
                  {row[column] == null ? "—" : String(row[column])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ChartBuilder({
  analysis,
  dataset,
}: {
  analysis: Analysis;
  dataset: Dataset;
}) {
  const [kind, setKind] = useState("grouped");
  const [x, setX] = useState(dataset.columns[0] || "");
  const [y, setY] = useState(
    dataset.columns.find((column) =>
      dataset.profile.types[column].match(/int|float/),
    ) || "",
  );
  const [aggregation, setAggregation] = useState("sum");
  const [chart, setChart] = useState<Chart | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const requiresY =
    kind === "scatter" || (kind === "grouped" && aggregation !== "count");
  const generate = async () => {
    setLoading(true);
    setError("");
    try {
      const result = await fetchJson<Chart>(
        `/api/analyses/${analysis.id}/visualize`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind, x, y, aggregation }),
        },
      );
      setChart(result);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Chart could not be generated.",
      );
    } finally {
      setLoading(false);
    }
  };
  return (
    <section className="card chart-builder">
      <div className="card-heading">
        <div>
          <h3>Visualization builder</h3>
          <p>Choose the exact features and aggregation to explore your data.</p>
        </div>
        <span className="metric-icon">
          <BarChart3 size={19} />
        </span>
      </div>
      <div className="builder-fields">
        <label>
          Chart type
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="grouped">Grouped aggregation</option>
            <option value="histogram">Histogram</option>
            <option value="category">Value frequency</option>
            <option value="scatter">Scatter plot</option>
            <option value="correlation">Correlation matrix</option>
          </select>
        </label>
        {kind !== "correlation" && (
          <label>
            {kind === "grouped" ? "Group by" : "X column"}
            <select value={x} onChange={(e) => setX(e.target.value)}>
              {dataset.columns.map((column) => (
                <option key={column}>{column}</option>
              ))}
            </select>
          </label>
        )}
        {requiresY && (
          <label>
            {kind === "grouped" ? "Metric" : "Y column"}
            <select value={y} onChange={(e) => setY(e.target.value)}>
              {dataset.columns.map((column) => (
                <option key={column}>{column}</option>
              ))}
            </select>
          </label>
        )}
        {kind === "grouped" && (
          <label>
            Aggregation
            <select
              value={aggregation}
              onChange={(e) => setAggregation(e.target.value)}
            >
              {["sum", "mean", "median", "min", "max", "count"].map(
                (operation) => (
                  <option key={operation}>{operation}</option>
                ),
              )}
            </select>
          </label>
        )}
        <button
          className="button primary"
          disabled={loading}
          onClick={() => void generate()}
        >
          {loading ? (
            <LoaderCircle size={17} className="spin" />
          ) : (
            <BarChart3 size={17} />
          )}{" "}
          Generate chart
        </button>
      </div>
      {error && <p className="error-banner">{error}</p>}
      {chart && <ChartCard chart={chart} />}
    </section>
  );
}

function App() {
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [tab, setTab] = useState<Tab>("Overview");
  const [options, setOptions] = useState<Options>({
    target: null,
    task: "Auto",
    model: "openrouter/free",
    api_key: "",
    use_ai: false,
    objective: "",
  });
  const [progress, setProgress] = useState<string[]>([]);
  const [livePlan, setLivePlan] = useState<Plan | null>(null);
  const [historyEntries, setHistoryEntries] = useState<HistoryEntry[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [settings, setSettings] = useState(false);
  const [mobile, setMobile] = useState(false);
  const [configured, setConfigured] = useState(false);
  const [messages, setMessages] = useState<
    {
      role: "user" | "assistant";
      text: string;
      model?: string;
      reply?: ChatReply;
    }[]
  >([]);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const initialized = useRef(false);

  const runAnalysis = useCallback(
    async (source: Dataset, config: Options, saveHistory = true) => {
      setBusy(true);
      setError("");
      setProgress([]);
      setLivePlan(null);
      setAnalysis(null);
      setMessages([]);
      try {
        const response = await fetch("/api/analyses", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: source.id,
            ...config,
            save_history: saveHistory,
          }),
        });
        if (!response.ok || !response.body)
          throw new Error(
            (await response.json().catch(() => ({}))).detail ||
              "Analysis could not start.",
          );
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let completed = false;
        const handle = (line: string) => {
          if (!line.trim()) return;
          const event = JSON.parse(line);
          if (event.type === "progress") {
            setProgress((current) => [...current, event.agent]);
            if (event.plan) setLivePlan(event.plan);
          }
          if (event.type === "error") throw new Error(event.message);
          if (event.type === "result") {
            setAnalysis(event.analysis);
            if (event.analysis.history_error)
              setError(event.analysis.history_error);
            completed = true;
          }
        };
        try {
          while (true) {
            const { done, value } = await reader.read();
            buffer += decoder.decode(value, { stream: !done });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";
            lines.forEach(handle);
            if (done) break;
          }
          handle(buffer);
          if (!completed)
            throw new Error(
              "Analysis connection ended before results were received.",
            );
        } finally {
          await reader.cancel().catch(() => {});
        }
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Unable to complete analysis.",
        );
      } finally {
        setBusy(false);
      }
    },
    [],
  );

  useEffect(() => {
    if (initialized.current) return;
    initialized.current = true;
    Promise.all([
      fetchJson<Dataset>("/api/datasets/demo"),
      fetchJson<{ ai_configured: boolean; model: string }>("/api/health"),
    ])
      .then(([demo, health]) => {
        const config = {
          target: "revenue",
          task: "Auto",
          model: health.model,
          api_key: "",
          use_ai: false,
          objective: "",
        };
        setDataset(demo);
        setConfigured(health.ai_configured);
        setOptions(config);
        setLoading(false);
        void runAnalysis(demo, config, false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  }, [runAnalysis]);

  const changeDataset = async (file?: File, example = "retail") => {
    setLoading(true);
    setError("");
    try {
      let data: Dataset;
      if (file) {
        const form = new FormData();
        form.append("file", file);
        data = await fetchJson("/api/datasets/upload", {
          method: "POST",
          body: form,
        });
      } else
        data = await fetchJson(
          example === "retail"
            ? "/api/datasets/demo"
            : `/api/datasets/examples/${example}`,
        );
      const next = {
        ...options,
        target: data.suggested_target || null,
        task: data.suggested_task || "Auto",
        objective: "",
      };
      setDataset(data);
      setOptions(next);
      setAnalysis(null);
      setProgress([]);
      setLivePlan(null);
      setMessages([]);
      setTab("Overview");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setLoading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  };
  const ask = async (text: string) => {
    if (!analysis || !text.trim() || asking) return;
    setAsking(true);
    setQuestion("");
    setMessages((old) => [...old, { role: "user", text }]);
    try {
      const response = await fetchJson<ChatReply>(
        `/api/analyses/${analysis.id}/chat`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: text,
            model: options.model,
            api_key: options.api_key,
            previous_question:
              messages.filter((message) => message.role === "user").at(-1)
                ?.text || "",
          }),
        },
      );
      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          text: response.answer,
          model: response.model,
          reply: response,
        },
      ]);
    } catch (err) {
      setMessages((old) => [
        ...old,
        {
          role: "assistant",
          text:
            err instanceof Error ? err.message : "OpenRouter request failed.",
        },
      ]);
    } finally {
      setAsking(false);
    }
  };
  const navigate = (next: Tab) => {
    setTab(next);
    setMobile(false);
  };
  useEffect(() => {
    if (tab !== "History") return;
    setHistoryLoading(true);
    fetchJson<HistoryEntry[]>("/api/history")
      .then(setHistoryEntries)
      .catch((err) => setError(err.message))
      .finally(() => setHistoryLoading(false));
  }, [tab, busy]);
  const restoreAnalysis = async (id: string) => {
    setHistoryLoading(true);
    setError("");
    try {
      const saved = await fetchJson<{ dataset: Dataset; analysis: Analysis }>(
        `/api/history/${id}`,
      );
      setDataset(saved.dataset);
      setAnalysis(saved.analysis);
      setProgress(saved.analysis.completed);
      setLivePlan(saved.analysis.plan);
      setMessages([]);
      setOptions((old) => ({
        ...old,
        target: saved.analysis.ml.target || null,
        task: saved.analysis.ml.task || "Auto",
        objective: saved.analysis.plan?.objective || "",
      }));
      setTab("Overview");
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Saved analysis could not be opened.",
      );
    } finally {
      setHistoryLoading(false);
    }
  };
  const status = busy
    ? "Running analysis"
    : analysis
      ? "Analysis complete"
      : "Ready for analysis";
  const renderWorkflow = () => (
    <section className="card workflow-card">
      <div className="card-heading">
        <div>
          <h3>Agent workflow</h3>
          <p>LangGraph orchestration</p>
        </div>
        <span className="badge subtle">
          {progress.length}/{livePlan?.steps.length || 6}
        </span>
      </div>
      {livePlan && (
        <div className="plan-info">
          <strong>{livePlan.source}</strong>
          <p>{livePlan.reason}</p>
        </div>
      )}
      <div className="workflow">
        {agents.map((agent, index) => {
          const done = progress.includes(agent.key);
          const active =
            busy &&
            !done &&
            agents.find(
              (a) =>
                !progress.includes(a.key) &&
                (!livePlan || livePlan.steps.includes(a.key)),
            )?.key === agent.key;
          const skipped =
            !done &&
            (!!analysis || (!!livePlan && !livePlan.steps.includes(agent.key)));
          return (
            <div
              className={`agent ${done ? "complete" : active ? "active" : ""}`}
              key={agent.key}
            >
              <div className="agent-icon">
                <agent.icon size={18} />
              </div>
              {index < agents.length - 1 && <span className="agent-line" />}
              <div className="agent-text">
                <strong>{agent.title}</strong>
                <small>{agent.subtitle}</small>
              </div>
              <span className={`agent-status ${done ? "done" : ""}`}>
                {done ? (
                  <Check size={15} />
                ) : active ? (
                  <LoaderCircle className="spin" size={15} />
                ) : skipped ? (
                  <span>—</span>
                ) : (
                  <CircleDot size={13} />
                )}
              </span>
            </div>
          );
        })}
      </div>
      <div className="workflow-footer">
        <span
          className={busy ? "dot amber" : analysis ? "dot green" : "dot gray"}
        />
        {status}
      </div>
    </section>
  );
  const metrics = dataset
    ? [
        {
          label: "Total records",
          value: dataset.profile.rows,
          hint: "Rows in original dataset",
          icon: Database,
        },
        {
          label: "Features",
          value: dataset.profile.columns,
          hint: "Data columns detected",
          icon: Table2,
        },
        {
          label: "Missing values",
          value: missingCount(dataset.profile),
          hint: "Cells requiring attention",
          icon: Activity,
        },
        {
          label: "Duplicate rows",
          value: dataset.profile.duplicates,
          hint: "Identical records detected",
          icon: FileSpreadsheet,
        },
      ]
    : [];
  const selectedCharts =
    analysis?.charts.filter(
      (chart) => chart.kind === "scatter" || chart.kind === "correlation",
    ) || [];
  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobile ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <Activity size={25} strokeWidth={2.5} />
          </div>
          <div>
            <strong>
              DataPilot<span> AI</span>
            </strong>
            <small>Data intelligence workspace</small>
          </div>
        </div>
        <div className="workspace">
          <span className="workspace-icon">
            <Database size={18} />
          </span>
          <div>
            <strong>My workspace</strong>
            <small>Local project</small>
          </div>
          <ChevronDown size={15} />
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {navigation.map((item) => (
            <button
              key={item.title}
              className={`nav-item ${tab === item.title ? "selected" : ""}`}
              onClick={() => navigate(item.title)}
            >
              <item.icon size={19} />
              {item.title}
              {tab === item.title && <span className="nav-indicator" />}
            </button>
          ))}
        </nav>
        <div className="nav-label tools-label">CONFIGURATION</div>
        <button className="nav-item" onClick={() => setSettings(true)}>
          <Settings size={19} />
          AI settings
        </button>
        <div className="sidebar-bottom">
          <div className="connection">
            <span className="dot green" />{" "}
            <div>
              <strong>Local engine</strong>
              <small>FastAPI · LangGraph</small>
            </div>
          </div>
          <div className="version">DataPilot v1.0</div>
        </div>
      </aside>
      {mobile && (
        <button
          className="overlay"
          aria-label="Close menu"
          onClick={() => setMobile(false)}
        />
      )}
      <main>
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="icon-button mobile-menu"
              onClick={() => setMobile(true)}
              aria-label="Open navigation"
            >
              <Menu size={21} />
            </button>
            <span>Workspace</span>
            <ChevronDown className="bread-arrow" size={13} />
            <strong>{tab}</strong>
          </div>
          <div className="top-actions">
            <span className="system-status">
              <span className="dot green" />
              Local API
            </span>
            <button
              className="icon-button"
              onClick={() => setSettings(true)}
              aria-label="AI Settings"
            >
              <Settings size={19} />
            </button>
          </div>
        </header>
        <div className="content">
          <div className="page-title">
            <div>
              <div className="eyebrow">
                <span className="dot green" /> DATA SCIENCE WORKSPACE
              </div>
              <h1>{tab === "Overview" ? "Analysis overview" : tab}</h1>
              <p>
                {tab === "Overview"
                  ? "Explore your data, uncover patterns and build predictive models."
                  : tab === "Dataset"
                    ? "Inspect source records, data types and quality."
                    : tab === "Visualizations"
                      ? "Explore distributions, relationships and correlations."
                      : tab === "ML models"
                        ? "Compare predictive models on held-out data."
                        : tab === "Reports"
                          ? "Review the findings produced by your agent workflow."
                          : tab === "History"
                            ? "Reopen saved analyses and datasets from your local workspace."
                            : "Ask questions and execute verified analytical tools on your dataset."}
              </p>
            </div>
            <div className="page-actions">
              <input
                ref={fileInput}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (file) void changeDataset(file);
                }}
              />
              <button
                className="button secondary"
                disabled={busy || loading || asking}
                onClick={() => fileInput.current?.click()}
              >
                <Upload size={17} /> Upload CSV
              </button>
              <button
                className="button primary"
                disabled={!dataset || busy || loading || asking}
                onClick={() => dataset && void runAnalysis(dataset, options)}
              >
                {busy ? (
                  <LoaderCircle size={18} className="spin" />
                ) : (
                  <Sparkles size={18} />
                )}{" "}
                {busy ? "Analyzing…" : "Run analysis"}
              </button>
            </div>
          </div>
          {error && (
            <div className="error-banner" role="alert">
              {error}
              <button
                className="icon-button"
                onClick={() => setError("")}
                aria-label="Dismiss error"
              >
                <X size={17} />
              </button>
            </div>
          )}
          {loading && !dataset ? (
            <div className="empty card">
              <LoaderCircle className="spin" size={32} />
              <h3>Loading workspace</h3>
            </div>
          ) : !dataset ? (
            <div className="empty card">
              <Database size={36} />
              <h3>Open a dataset</h3>
              <button
                className="button secondary"
                onClick={() => void changeDataset()}
              >
                Load sample data
              </button>
            </div>
          ) : (
            <>
              <section className="dataset-bar">
                <div className="file-icon">
                  <FileSpreadsheet size={24} />
                </div>
                <div className="file-info">
                  <strong>{dataset.name}</strong>
                  <span>
                    {dataset.demo ? "Sample dataset" : "Local dataset"} ·{" "}
                    {format(dataset.profile.rows)} rows
                  </span>
                </div>
                <span className="divider" />
                <div className="field-inline">
                  <label htmlFor="target">Prediction target</label>
                  <select
                    id="target"
                    value={options.target || ""}
                    disabled={busy}
                    onChange={(e) =>
                      setOptions({ ...options, target: e.target.value || null })
                    }
                  >
                    <option value="">None</option>
                    {dataset.columns.map((col) => (
                      <option key={col}>{col}</option>
                    ))}
                  </select>
                </div>
                <div className="field-inline task-field">
                  <label htmlFor="task">Task</label>
                  <select
                    id="task"
                    aria-label="Prediction task"
                    value={options.task}
                    disabled={busy}
                    onChange={(e) =>
                      setOptions({ ...options, task: e.target.value })
                    }
                  >
                    <option>Auto</option>
                    <option>Regression</option>
                    <option>Classification</option>
                  </select>
                </div>
                <div className="field-inline">
                  <label htmlFor="demo-samples">Examples</label>
                  <select
                    id="demo-samples"
                    aria-label="Load example dataset"
                    value=""
                    disabled={busy || loading || asking}
                    onChange={(e) => {
                      if (e.target.value)
                        void changeDataset(undefined, e.target.value);
                    }}
                  >
                    <option value="">Choose dataset</option>
                    <option value="retail">Retail sales</option>
                    <option value="iris">UCI Iris</option>
                    <option value="wine">UCI Red wine quality</option>
                  </select>
                </div>
              </section>
              {tab === "Overview" && (
                <section className="card objective-card">
                  <div className="metric-icon">
                    <GitBranch size={19} />
                  </div>
                  <div className="objective-field">
                    <label htmlFor="objective">Analysis objective</label>
                    <input
                      id="objective"
                      value={options.objective}
                      disabled={busy}
                      onChange={(e) =>
                        setOptions({ ...options, objective: e.target.value })
                      }
                      placeholder="e.g. Quality audit, or predict revenue and visualize trends"
                    />
                  </div>
                  <button
                    className="button secondary compact"
                    disabled={busy}
                    onClick={() => setSettings(true)}
                  >
                    <Settings size={15} /> Planner settings
                  </button>
                </section>
              )}
              {tab === "Overview" && (
                <>
                  <div className="metrics-grid">
                    {metrics.map((metric) => (
                      <section className="card metric" key={metric.label}>
                        <div className="metric-top">
                          <span>{metric.label}</span>
                          <span className="metric-icon">
                            <metric.icon size={19} />
                          </span>
                        </div>
                        <strong>{format(metric.value)}</strong>
                        <p>{metric.hint}</p>
                      </section>
                    ))}
                  </div>
                  <div className="dashboard-grid">
                    <div className="main-panel">
                      <section className="card insight-card">
                        <div className="insight-copy">
                          <span className="insight-kicker">
                            <Sparkles size={15} /> ANALYSIS SUMMARY
                          </span>
                          <h2>
                            {analysis
                              ? "Your data story is ready."
                              : busy
                                ? "Agents are working."
                                : "Start exploring your data."}
                          </h2>
                          <p>
                            {analysis
                              ? `${format(analysis.profile.clean_rows)} unique records analyzed. ${analysis.statistics.correlations.length && analysis.charts.length ? "The strongest numeric relationship was identified and visualized." : "Your dataset quality report is available."}`
                              : "Run the coordinated data analysis workflow to generate findings and charts."}
                          </p>
                          <button
                            className="insight-link"
                            disabled={!analysis}
                            onClick={() => navigate("Reports")}
                          >
                            View full report <ArrowRight size={17} />
                          </button>
                        </div>
                        <div className="insight-art" aria-hidden="true">
                          <div className="abstract-ring ring-one" />
                          <div className="abstract-ring ring-two" />
                          <div className="abstract-bars">
                            <i />
                            <i />
                            <i />
                            <i />
                            <i />
                            <i />
                          </div>
                          <Sparkles size={30} />
                        </div>
                      </section>
                      <div className="section-header">
                        <h2>Key insights</h2>
                        <button
                          className="text-button"
                          onClick={() => navigate("Visualizations")}
                        >
                          All visualizations <ArrowRight size={15} />
                        </button>
                      </div>
                      {analysis?.charts.length ? (
                        <div className="charts-grid overview-charts">
                          {(selectedCharts.length
                            ? selectedCharts
                            : analysis.charts
                          )
                            .slice(0, 2)
                            .map((chart, index) => (
                              <ChartCard key={index} chart={chart} />
                            ))}
                        </div>
                      ) : (
                        <div className="card empty small">
                          <BarChart3 size={30} />
                          <p>
                            {analysis
                              ? "Visualization was skipped by the analysis plan."
                              : "Charts will appear after analysis."}
                          </p>
                        </div>
                      )}
                    </div>
                    {renderWorkflow()}
                  </div>
                </>
              )}
              {tab === "Dataset" && (
                <div className="stack">
                  <DatasetTable dataset={dataset} />
                  <section className="card">
                    <div className="card-heading">
                      <h3>Data quality & schema</h3>
                      {analysis && (
                        <a
                          className="button secondary compact"
                          href={`/api/analyses/${analysis.id}/cleaned`}
                        >
                          <ArrowDownToLine size={15} /> Cleaned CSV
                        </a>
                      )}
                    </div>
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Column</th>
                            <th>Data type</th>
                            <th>Missing</th>
                            <th>Outliers</th>
                          </tr>
                        </thead>
                        <tbody>
                          {dataset.columns.map((col) => (
                            <tr key={col}>
                              <td>{col}</td>
                              <td>
                                <span className="badge subtle">
                                  {dataset.profile.types[col]}
                                </span>
                              </td>
                              <td>{dataset.profile.missing[col]}</td>
                              <td>
                                {analysis?.statistics.outliers[col] ?? "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                  {analysis &&
                    Object.keys(analysis.statistics.summary).length > 0 && (
                      <section className="card">
                        <div className="card-heading">
                          <h3>Descriptive statistics</h3>
                        </div>
                        <div className="table-scroll">
                          <table>
                            <thead>
                              <tr>
                                <th>Feature</th>
                                {[
                                  "count",
                                  "mean",
                                  "std",
                                  "min",
                                  "25%",
                                  "50%",
                                  "75%",
                                  "max",
                                ].map((key) => (
                                  <th key={key}>{key}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {Object.entries(analysis.statistics.summary).map(
                                ([col, values]) => (
                                  <tr key={col}>
                                    <td>{col}</td>
                                    {[
                                      "count",
                                      "mean",
                                      "std",
                                      "min",
                                      "25%",
                                      "50%",
                                      "75%",
                                      "max",
                                    ].map((key) => (
                                      <td key={key}>
                                        {values[key] === null
                                          ? "—"
                                          : (values[key] ?? "—")}
                                      </td>
                                    ))}
                                  </tr>
                                ),
                              )}
                            </tbody>
                          </table>
                        </div>
                      </section>
                    )}
                </div>
              )}
              {tab === "Visualizations" &&
                (analysis ? (
                  <div className="stack">
                    <ChartBuilder
                      key={analysis.id}
                      analysis={analysis}
                      dataset={dataset}
                    />
                    <div className="charts-grid">
                      {analysis.charts.map((chart, i) => (
                        <ChartCard key={i} chart={chart} />
                      ))}
                    </div>
                  </div>
                ) : (
                  <Empty
                    title="No visualizations yet"
                    description="Run analysis to generate charts."
                  />
                ))}
              {tab === "ML models" &&
                (analysis?.ml.status === "Completed" ? (
                  <div className="stack">
                    <div className="ml-summary card">
                      <div className="metric-icon large">
                        <FlaskConical size={25} />
                      </div>
                      <div>
                        <span className="badge success">
                          CROSS-VALIDATION WINNER
                        </span>
                        <h2>{analysis.ml.best}</h2>
                        <p>
                          {analysis.ml.task} · target: {analysis.ml.target} ·{" "}
                          {analysis.ml.cv_folds} folds ·{" "}
                          {analysis.ml.train_rows} development /{" "}
                          {analysis.ml.test_rows} untouched holdout records
                        </p>
                      </div>
                    </div>
                    <section className="card">
                      <div className="card-heading">
                        <div>
                          <h3>Cross-validation comparison</h3>
                          <p>
                            Models were ranked before evaluating the independent
                            holdout.
                          </p>
                        </div>
                      </div>
                      <div className="table-scroll">
                        <table>
                          <thead>
                            <tr>
                              <th>Model</th>
                              {(analysis.ml.task === "Classification"
                                ? ["accuracy", "f1"]
                                : ["r2", "mae"]
                              ).map((metric) => (
                                <th key={metric}>{metric.toUpperCase()}</th>
                              ))}
                              <th>CV deviation</th>
                            </tr>
                          </thead>
                          <tbody>
                            {analysis.ml.models?.map((model) => (
                              <tr key={model.model}>
                                <td>
                                  {model.model}{" "}
                                  {model.baseline && (
                                    <span className="badge subtle">
                                      Baseline
                                    </span>
                                  )}
                                </td>
                                {(analysis.ml.task === "Classification"
                                  ? (["accuracy", "f1"] as const)
                                  : (["r2", "mae"] as const)
                                ).map((metric) => (
                                  <td key={metric}>{model[metric]}</td>
                                ))}
                                <td>{model.cv_std}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <div className="chart-area ml-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={analysis.ml.models}>
                            <CartesianGrid
                              vertical={false}
                              strokeDasharray="3 3"
                            />
                            <XAxis dataKey="model" />
                            <YAxis />
                            <Tooltip />
                            <Bar
                              dataKey={
                                analysis.ml.task === "Classification"
                                  ? "f1"
                                  : "r2"
                              }
                              fill="#288f7f"
                              radius={[6, 6, 0, 0]}
                              isAnimationActive={false}
                            />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </section>
                    <div className="charts-grid">
                      <section className="card inspection-card">
                        <div className="card-heading">
                          <div>
                            <h3>Independent holdout</h3>
                            <p>Final metrics after model selection</p>
                          </div>
                        </div>
                        <EvidenceTable
                          rows={Object.entries(
                            analysis.ml.test_metrics || {},
                          ).map(([metric, value]) => ({
                            metric: metric.toUpperCase(),
                            winner: value,
                            baseline:
                              analysis.ml.baseline_metrics?.[metric] ?? null,
                          }))}
                        />
                      </section>
                      <section className="card inspection-card">
                        <div className="card-heading">
                          <div>
                            <h3>Feature selection</h3>
                            <p>
                              Fitted independently within each training fold
                            </p>
                          </div>
                        </div>
                        <p className="feature-list">
                          {analysis.ml.selected_features?.join(", ")}
                        </p>
                        {Object.keys(analysis.ml.excluded_features || {})
                          .length > 0 && (
                          <EvidenceTable
                            rows={Object.entries(
                              analysis.ml.excluded_features || {},
                            ).map(([feature, reason]) => ({ feature, reason }))}
                          />
                        )}
                      </section>
                    </div>
                    {analysis.ml.diagnostics?.kind === "residual" && (
                      <ChartCard
                        chart={{
                          kind: "scatter",
                          title: "Holdout residuals",
                          x: "Predicted value",
                          y: "Actual - predicted",
                          data: analysis.ml.diagnostics.data,
                        }}
                      />
                    )}
                    {analysis.ml.diagnostics?.kind === "confusion" && (
                      <section className="card inspection-card">
                        <div className="card-heading">
                          <div>
                            <h3>Holdout confusion matrix</h3>
                            <p>
                              Rows are actual classes; columns are predicted
                              classes.
                            </p>
                          </div>
                        </div>
                        <div className="table-scroll">
                          <table>
                            <thead>
                              <tr>
                                <th>Actual / predicted</th>
                                {analysis.ml.diagnostics.labels.map((label) => (
                                  <th key={label}>{label}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {analysis.ml.diagnostics.matrix.map((row, i) => (
                                <tr key={i}>
                                  <th>
                                    {analysis.ml.diagnostics?.kind ===
                                    "confusion"
                                      ? analysis.ml.diagnostics.labels[i]
                                      : ""}
                                  </th>
                                  {row.map((value, j) => (
                                    <td
                                      key={j}
                                      className={
                                        i === j ? "confusion-diagonal" : ""
                                      }
                                    >
                                      {value}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </section>
                    )}
                  </div>
                ) : (
                  <Empty
                    title="No model results"
                    description={
                      analysis?.ml.reason ||
                      "Select a prediction target and run analysis."
                    }
                  />
                ))}
              {tab === "Reports" &&
                (analysis ? (
                  <section className="card report-card">
                    <div className="card-heading">
                      <div>
                        <h3>Analysis report</h3>
                        <p>{analysis.ai_status}</p>
                      </div>
                      <div className="page-actions">
                        <a
                          className="button primary"
                          href={`/api/analyses/${analysis.id}/report.pdf`}
                        >
                          <ArrowDownToLine size={17} /> PDF report
                        </a>
                        <a
                          className="button secondary"
                          href={`/api/analyses/${analysis.id}/report`}
                        >
                          <ArrowDownToLine size={17} /> Markdown
                        </a>
                      </div>
                    </div>
                    <Markdown value={analysis.report} />
                  </section>
                ) : (
                  <Empty
                    title="No report generated"
                    description="Run analysis to generate a downloadable report."
                  />
                ))}
              {tab === "AI assistant" &&
                (analysis ? (
                  <section className="card chat-card">
                    <div className="card-heading">
                      <div className="chat-heading">
                        <span className="metric-icon large">
                          <Bot size={25} />
                        </span>
                        <div>
                          <h3>DataPilot assistant</h3>
                          <p>
                            Tool planner · local execution · evidence
                            verification
                          </p>
                        </div>
                      </div>
                      <button
                        className="button secondary compact"
                        onClick={() => setSettings(true)}
                      >
                        <Settings size={16} /> Configure
                      </button>
                    </div>
                    <div className="chat-messages">
                      {!messages.length && (
                        <div className="chat-welcome">
                          <Sparkles size={28} />
                          <h2>What would you like to discover?</h2>
                          <p>
                            Ask about data quality, relationships or the model
                            results.
                          </p>
                          <div className="suggestions">
                            {[
                              "What are the strongest relationships?",
                              "Summarize data quality",
                              "Explain the best predictive model",
                              ...(dataset.columns.includes("revenue") &&
                              dataset.columns.includes("region")
                                ? ["Compare total revenue by region"]
                                : []),
                            ].map((q) => (
                              <button key={q} onClick={() => void ask(q)}>
                                {q}
                                <ArrowRight size={15} />
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                      {messages.map((message, i) => (
                        <div key={i} className={`message ${message.role}`}>
                          <span className="message-author">
                            {message.role === "user" ? "You" : "DataPilot AI"}
                          </span>
                          <Markdown value={message.text} />
                          {message.model && <small>{message.model}</small>}
                          {message.reply && (
                            <>
                              <div className="trace-row">
                                {message.reply.trace.map((step) => (
                                  <span key={step} className="badge subtle">
                                    <Check size={12} /> {step}
                                  </span>
                                ))}
                                {message.reply.verified && (
                                  <span className="badge success">
                                    Verified evidence
                                  </span>
                                )}
                              </div>
                              {message.reply.chart && (
                                <ChartCard chart={message.reply.chart} />
                              )}
                              <EvidenceTable rows={message.reply.evidence} />
                            </>
                          )}
                        </div>
                      ))}
                      {asking && (
                        <div className="message assistant">
                          <LoaderCircle className="spin" size={18} /> Analyzing
                          evidence…
                        </div>
                      )}
                    </div>
                    <form
                      className="chat-input"
                      onSubmit={(e) => {
                        e.preventDefault();
                        void ask(question);
                      }}
                    >
                      <input
                        aria-label="Ask a question"
                        value={question}
                        onChange={(e) => setQuestion(e.target.value)}
                        placeholder="Ask a question about your dataset…"
                      />
                      <button
                        className="button primary"
                        disabled={!question.trim() || asking}
                        type="submit"
                      >
                        <Send size={18} />
                      </button>
                    </form>
                    <small className="chat-note">
                      Questions execute defined tools locally. OpenRouter can
                      choose tools using the schema and your question when
                      configured.
                    </small>
                  </section>
                ) : (
                  <Empty
                    title="Analyze a dataset first"
                    description="The assistant answers from your computed statistics and results."
                  />
                ))}
              {tab === "History" && (
                <section className="card inspection-card">
                  <div className="card-heading">
                    <div>
                      <h3>Saved analyses</h3>
                      <p>
                        Explicit analysis runs are saved automatically in the
                        local SQLite database.
                      </p>
                    </div>
                    <span className="badge subtle">
                      {historyEntries.length} saved
                    </span>
                  </div>
                  {historyLoading ? (
                    <div className="empty small">
                      <LoaderCircle className="spin" size={28} />
                    </div>
                  ) : historyEntries.length ? (
                    <div className="table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Dataset</th>
                            <th>Created</th>
                            <th>Records</th>
                            <th>Target</th>
                            <th></th>
                          </tr>
                        </thead>
                        <tbody>
                          {historyEntries.map((entry) => (
                            <tr key={entry.id}>
                              <td>{entry.name}</td>
                              <td>
                                {new Date(entry.created_at).toLocaleString()}
                              </td>
                              <td>{entry.rows}</td>
                              <td>{entry.target || "—"}</td>
                              <td>
                                <button
                                  className="button secondary compact"
                                  disabled={busy || asking}
                                  onClick={() => void restoreAnalysis(entry.id)}
                                >
                                  Open <ArrowRight size={15} />
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <Empty
                      title="No saved analyses"
                      description="Run an analysis to save it here."
                    />
                  )}
                </section>
              )}
            </>
          )}
          <footer className="footer">
            DataPilot AI <span>•</span> Advanced AI project <span>•</span>{" "}
            Powered by LangGraph
          </footer>
        </div>
      </main>
      {settings && (
        <div className="modal-backdrop" onClick={() => setSettings(false)}>
          <section
            className="settings-modal card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="settings-title"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="card-heading">
              <div>
                <h2 id="settings-title">AI settings</h2>
                <p>Configure your OpenRouter inference connection.</p>
              </div>
              <button
                className="icon-button"
                onClick={() => setSettings(false)}
                aria-label="Close settings"
              >
                <X size={21} />
              </button>
            </div>
            <label>
              API key
              <input
                type="password"
                value={options.api_key}
                placeholder={
                  configured
                    ? "Configured on server"
                    : "Enter a regular OpenRouter API key"
                }
                onChange={(e) =>
                  setOptions({ ...options, api_key: e.target.value })
                }
              />
            </label>
            <label>
              Free model
              <select
                value={options.model}
                onChange={(e) =>
                  setOptions({ ...options, model: e.target.value })
                }
              >
                {[
                  ...new Set([
                    options.model,
                    "openrouter/free",
                    "nvidia/nemotron-3-ultra-550b-a55b:free",
                    "google/gemma-4-31b-it:free",
                  ]),
                ].map((model) => (
                  <option key={model}>{model}</option>
                ))}
              </select>
            </label>
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={options.use_ai}
                onChange={(e) =>
                  setOptions({ ...options, use_ai: e.target.checked })
                }
              />
              <span>
                <strong>Use OpenRouter for planning and interpretation</strong>
                <small>
                  Let the model select agents using the objective and schema,
                  then interpret aggregate analysis results.
                </small>
              </span>
            </label>
            <button
              className="button primary"
              onClick={() => setSettings(false)}
            >
              Done <Check size={17} />
            </button>
          </section>
        </div>
      )}
    </div>
  );
}

function Empty({ title, description }: { title: string; description: string }) {
  return (
    <section className="card empty">
      <Database size={35} />
      <h3>{title}</h3>
      <p>{description}</p>
    </section>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
