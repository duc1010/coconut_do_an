import "./styles/integration.css";
import { Navigate, Route, Routes } from 'react-router-dom';
import Sidebar from './components/Sidebar.jsx';
import Header from './components/Header.jsx';
import Dashboard from './pages/Dashboard.jsx';
import Detection from './pages/Detection.jsx';
import History from './pages/History.jsx';
import Feedback from './pages/Feedback.jsx';

export default function App() {
  return <div className="app-shell">
    <Sidebar />
    <main className="main"><Header /><div className="content">
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/detection" element={<Detection />} />
        <Route path="/history" element={<History />} />
        <Route path="/feedback" element={<Feedback />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div></main>
  </div>;
}
