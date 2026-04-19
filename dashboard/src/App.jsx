import React, { useState } from 'react'
import { 
  Zap, 
  Target, 
  Cpu, 
  Layers, 
  ChevronRight, 
  Activity, 
  ShieldCheck,
  BarChart3,
  Search
} from 'lucide-react'
import { motion, AnimatePresence } from 'framer-motion'
import dashboardData from './data/dashboard_data.json'

const App = () => {
  const [selectedModel, setSelectedModel] = useState(dashboardData[0])

  return (
    <div className="dashboard-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="logo">
          <Zap size={28} fill="currentColor" />
          <span>SPNN.io</span>
        </div>

        <div className="nav-section">
          <h3 className="nav-section-title">Experiments</h3>
          <div className="model-list">
            {dashboardData.map((model) => (
              <div 
                key={model.lambda} 
                className={`model-item ${selectedModel.lambda === model.lambda ? 'active' : ''}`}
                onClick={() => setSelectedModel(model)}
              >
                <div style={{ display: 'flex', flexDirection: 'column' }}>
                  <span style={{ fontSize: '0.875rem', fontWeight: 600 }}>λ = {model.lambda}</span>
                  <span style={{ fontSize: '0.625rem', opacity: 0.8 }}>Sparsity Pressure</span>
                </div>
                <ChevronRight size={16} />
              </div>
            ))}
          </div>
        </div>

        <div style={{ marginTop: 'auto' }} className="glass-panel stat-card">
          <div className="stat-label">Model Engine</div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--accent)', fontSize: '0.875rem' }}>
            <Activity size={14} />
            DeepSelfPruningNet v2.0
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        <motion.div 
          key={selectedModel.lambda}
          initial={{ opacity: 0, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5 }}
        >
          <header className="header-row">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end' }}>
              <div>
                <h1 className="title-glow">Experimental Dashboard</h1>
                <p style={{ color: 'var(--text-dim)' }}>Analyzing Self-Pruning Architecture Efficiency for λ = {selectedModel.lambda}</p>
              </div>
              <div className="badge badge-blue">
                <ShieldCheck size={12} style={{ marginRight: '4px' }} />
                Validation Complete
              </div>
            </div>
          </header>

          {/* Stats Grid */}
          <div className="stats-grid">
            <StatCard 
              icon={<Target className="text-primary" />} 
              label="Test Accuracy" 
              value={`${selectedModel.accuracy}%`} 
              trend={selectedModel.lambda < 1 ? "+2.4% vs baseline" : "-12.1% degradation"}
            />
            <StatCard 
              icon={<Layers className="text-secondary" />} 
              label="Overall Sparsity" 
              value={`${selectedModel.sparsity_total}%`} 
              trend="Parameters Removed"
            />
            <StatCard 
              icon={<Activity className="text-accent" />} 
              label="Inference Latency" 
              value={`${selectedModel.performance.opt_latency}ms`} 
              trend={`${selectedModel.performance.speedup}x Faster`}
            />
          </div>

          <div className="chart-section">
            <div className="glass-panel chart-panel">
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '2rem' }}>
                <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <BarChart3 size={20} color="var(--primary)" />
                  Layer Sparsity Analysis
                </h3>
                <span className="badge badge-cyan">Static Analysis</span>
              </div>
              
              <div className="layer-meter-container">
                {selectedModel.layers.map((layer) => (
                  <LayerMeter key={layer.name} layer={layer} />
                ))}
              </div>

              <div style={{ marginTop: '2rem', paddingTop: '1.5rem', borderTop: '1px solid var(--glass-border)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
                  <span style={{ fontSize: '0.875rem', color: 'var(--text-dim)' }}>Architecture Complexity</span>
                  <span style={{ fontSize: '0.875rem', fontWeight: 600 }}>{selectedModel.performance.speedup}x Optimization</span>
                </div>
                <div className="meter-bg" style={{ height: '4px' }}>
                  <motion.div 
                    className="meter-fill" 
                    style={{ background: 'var(--success)' }}
                    initial={{ width: 0 }}
                    animate={{ width: `${(selectedModel.performance.speedup / 8) * 100}%` }}
                  />
                </div>
              </div>
            </div>

            <div className="glass-panel chart-panel">
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '2rem' }}>
                <h3 style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <Search size={20} color="var(--accent)" />
                  Live Inference Test
                </h3>
              </div>
              
              <p style={{ fontSize: '0.875rem', color: 'var(--text-dim)', marginBottom: '1.5rem' }}>
                Results from "Collapsed" model inference on CIFAR-10 test set candidates.
              </p>

              <div className="sample-grid">
                {selectedModel.samples.map((sample) => (
                  <div key={sample.id} className="sample-card glass-panel">
                    <div className="sample-img-placeholder">
                      <Layers size={24} color="#475569" />
                      <span className="confidence-badge">{sample.confidence}%</span>
                    </div>
                    <div style={{ fontSize: '0.75rem', fontWeight: 800, textTransform: 'uppercase' }}>
                      {sample.prediction}
                    </div>
                  </div>
                ))}
              </div>
              
              <button style={{
                width: '100%',
                marginTop: '1.5rem',
                padding: '0.75rem',
                background: 'var(--bg-slate)',
                border: '1px solid var(--glass-border)',
                borderRadius: '8px',
                color: 'white',
                fontSize: '0.875rem',
                cursor: 'pointer'
              }}>
                Run Batch Analysis
              </button>
            </div>
          </div>
        </motion.div>
      </main>
    </div>
  )
}

const StatCard = ({ icon, label, value, trend }) => (
  <div className="glass-panel stat-card">
    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
      {icon}
      <span className="stat-label">{label}</span>
    </div>
    <div className="stat-value">{value}</div>
    <div className="stat-trend" style={{ color: trend.includes('-') ? '#f87171' : 'var(--success)' }}>
      {trend}
    </div>
  </div>
)

const LayerMeter = ({ layer }) => (
  <div className="layer-item">
    <div className="layer-header">
      <span style={{ fontWeight: 600 }}>{layer.name}</span>
      <span style={{ color: 'var(--text-dim)' }}>{layer.sparsity}% Sparse</span>
    </div>
    <div className="meter-bg">
      <motion.div 
        className="meter-fill"
        initial={{ width: 0 }}
        animate={{ width: `${layer.sparsity}%` }}
        transition={{ duration: 1, ease: "easeOut" }}
      />
    </div>
  </div>
)

export default App
