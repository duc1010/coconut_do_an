import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
const target=process.env.COCONUT_API_PROXY || "http://127.0.0.1:8000";
export default defineConfig({plugins:[react()],server:{host:"127.0.0.1",proxy:{"/api":target,"/health":target,"/metrics":target}}});
