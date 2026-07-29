import { BrowserRouter, Route, Routes } from 'react-router-dom'
import './App.css'
import { HomePage } from './pages/HomePage'
import { RecognizePage } from './pages/RecognizePage'
import { ServerRecognizePage } from './pages/ServerRecognizePage'
import { AnnotatePage } from './pages/AnnotatePage'

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/recognize" element={<RecognizePage />} />
        <Route path="/server-recognize" element={<ServerRecognizePage />} />
        <Route path="/annotate" element={<AnnotatePage />} />
      </Routes>
    </BrowserRouter>
  )
}

export default App
