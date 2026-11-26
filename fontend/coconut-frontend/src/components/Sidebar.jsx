import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  ScanSearch,
  History,
  MessageSquare,
  Sprout,
  CircleAlert,
} from "lucide-react";

const menuItems = [
  {
    path: "/",
    name: "Dashboard",
    icon: LayoutDashboard,
  },
  {
    path: "/detection",
    name: "UAV Analysis",
    icon: ScanSearch,
  },
  {
    path: "/history",
    name: "Prediction History",
    icon: History,
  },
  {
    path: "/feedback",
    name: "Feedback",
    icon: MessageSquare,
  },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      {/* Logo and project name */}
      <div className="brand">
        <Sprout size={28} />

        <div>
          <strong>CoconutVision</strong>
          <small>UAV AI Platform</small>
        </div>
      </div>

      {/* Navigation menu */}
      <p className="nav-caption">WORKSPACE</p>

      <nav>
        {menuItems.map((item) => {
          const Icon = item.icon;

          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              className={({ isActive }) =>
                `nav-link ${isActive ? "active" : ""}`
              }
            >
              <Icon size={19} />
              <span>{item.name}</span>
            </NavLink>
          );
        })}
      </nav>

      {/* Model status */}
      <div className="sidebar-bottom">
        <div className="model-status">
          <CircleAlert size={16} />
          <span>Model Not Connected</span>
        </div>

        <small>Coconut Palm Detection System</small>
      </div>
    </aside>
  );
}
