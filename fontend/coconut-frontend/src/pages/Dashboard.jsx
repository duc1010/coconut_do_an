import { Link } from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  CalendarDays,
  CheckCircle2,
  CloudUpload,
  Cpu,
  FileImage,
  History,
  Leaf,
  MessageSquare,
  ScanSearch,
  ShieldCheck,
  Sprout,
  TrendingUp,
} from "lucide-react";

import { getHistory, getFeedback } from "../services/storage.js";

export default function Dashboard() {
  const history = getHistory();
  const feedback = getFeedback();

  const recentActivity = history.slice(0, 5);

  const today = new Date().toLocaleDateString("en-US", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });

  const stats = [
    {
      title: "Total Uploads",
      value: history.length,
      subtitle: "Files recorded locally",
      icon: CloudUpload,
      color: "green",
    },
    {
      title: "Detected Palms",
      value: "—",
      subtitle: "Waiting for AI model",
      icon: Sprout,
      color: "blue",
    },
    {
      title: "Estimated Yield",
      value: "—",
      subtitle: "Yield model not connected",
      icon: TrendingUp,
      color: "orange",
    },
    {
      title: "Feedback Records",
      value: feedback.length,
      subtitle: "User feedback received",
      icon: MessageSquare,
      color: "purple",
    },
  ];

  return (
    <div className="dashboard-page">
      {/* PAGE HEADING */}
      <div className="dashboard-heading">
        <div>
          <div className="eyebrow">COCONUTVISION / OVERVIEW</div>

          <h1>Plantation Intelligence</h1>

          <p className="muted">
            Monitor, analyze, and manage coconut plantation data from UAV
            imagery.
          </p>
        </div>

        <div className="dashboard-date">
          <CalendarDays size={17} />
          <span>{today}</span>
        </div>
      </div>

      {/* KPI CARDS */}
      <div className="dashboard-stats">
        {stats.map((stat) => {
          const Icon = stat.icon;

          return (
            <div className="stat-card" key={stat.title}>
              <div className="stat-top">
                <span>{stat.title}</span>

                <div className={`stat-icon ${stat.color}`}>
                  <Icon size={21} />
                </div>
              </div>

              <div className="stat-value">{stat.value}</div>

              <p>{stat.subtitle}</p>
            </div>
          );
        })}
      </div>

      {/* HERO BANNER */}
      <section className="dashboard-hero">
        <div className="hero-content">
          <div className="hero-label">
            <Leaf size={15} />
            AI-POWERED AGRICULTURE
          </div>

          <h2>
            Smarter Coconut
            <br />
            Plantation Monitoring
          </h2>

          <p>
            Analyze aerial imagery, detect coconut palms, and support yield
            estimation through a multi-stage deep learning framework.
          </p>

          <Link to="/detection" className="hero-action">
            Start UAV Analysis
            <ArrowRight size={18} />
          </Link>
        </div>

        <div className="hero-visual">
          <img
            src="/images/coconut-plantation.jpg"
            alt="Coconut plantation aerial view"
            onError={(event) => {
              event.currentTarget.style.display = "none";
            }}
          />
        </div>
      </section>

      {/* CONTENT GRID */}
      <div className="dashboard-content-grid">
        {/* ANALYSIS ACTIVITY */}
        <section className="dashboard-panel">
          <div className="panel-heading">
            <div>
              <h3>Analysis Activity</h3>
              <p>Overview of recorded analysis activity</p>
            </div>

            <div className="panel-icon">
              <BarChart3 size={19} />
            </div>
          </div>

          <div className="dashboard-empty">
            <BarChart3 size={40} strokeWidth={1.4} />
            <strong>No analysis data yet</strong>
            <p>Analysis statistics will appear here after model integration.</p>
          </div>
        </section>

        {/* RECENT ACTIVITY */}
        <section className="dashboard-panel">
          <div className="panel-heading">
            <div>
              <h3>Recent Activity</h3>
              <p>Latest uploaded UAV files</p>
            </div>

            <Link to="/history" className="view-all">
              View all
              <ArrowUpRight size={16} />
            </Link>
          </div>

          {recentActivity.length === 0 ? (
            <div className="dashboard-empty">
              <History size={40} strokeWidth={1.4} />
              <strong>No recent activity</strong>
              <p>Uploaded files will be listed here.</p>
            </div>
          ) : (
            <div className="activity-list">
              {recentActivity.map((item, index) => (
                <div className="activity-item" key={index}>
                  <div className="activity-icon">
                    <FileImage size={19} />
                  </div>

                  <div className="activity-info">
                    <strong>
                      {item.filename || item.name || "UAV Upload"}
                    </strong>

                    <span>
                      {item.createdAt || item.timestamp || "Recorded upload"}
                    </span>
                  </div>

                  <CheckCircle2 size={18} />
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* SYSTEM STATUS */}
      <section className="system-section">
        <div className="section-heading">
          <div>
            <h3>System Overview</h3>
            <p>Application modules and availability</p>
          </div>
        </div>

        <div className="system-grid">
          <div className="system-card">
            <div className="system-icon">
              <FileImage size={22} />
            </div>

            <div>
              <strong>UAV Data Upload</strong>
              <p>Image and video input</p>
            </div>

            <span className="system-badge ready">Available</span>
          </div>

          <div className="system-card">
            <div className="system-icon">
              <Cpu size={22} />
            </div>

            <div>
              <strong>AI Inference</strong>
              <p>Detection and yield models</p>
            </div>

            <span className="system-badge offline">Offline</span>
          </div>

          <div className="system-card">
            <div className="system-icon">
              <ShieldCheck size={22} />
            </div>

            <div>
              <strong>Analysis Workspace</strong>
              <p>Frontend preparation</p>
            </div>

            <span className="system-badge ready">Available</span>
          </div>
        </div>
      </section>

      {/* QUICK ACTION */}
      <div className="dashboard-bottom-action">
        <div>
          <ScanSearch size={22} />
          <span>Ready to explore your UAV imagery?</span>
        </div>

        <Link to="/detection">
          Open Analysis Workspace
          <ArrowRight size={17} />
        </Link>
      </div>
    </div>
  );
}
