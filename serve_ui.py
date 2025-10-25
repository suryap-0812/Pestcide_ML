#!/usr/bin/env python3
"""
Safefarm UI Web Server
Serves the HTML interface for Safefarm Pesticide Safety Prediction
"""

import http.server
import socketserver
import webbrowser
import threading
import time
import os
import sys
from pathlib import Path

class SafefarmHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Custom HTTP request handler for Safefarm UI"""
    
    def end_headers(self):
        # Add CORS headers to allow API communication
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()
    
    def do_OPTIONS(self):
        # Handle preflight requests
        self.send_response(200)
        self.end_headers()
    
    def log_message(self, format, *args):
        # Custom logging format
        print(f"🌐 {self.address_string()} - {format % args}")

def check_api_status():
    """Check if the Safefarm API is running"""
    try:
        import requests
        response = requests.get('http://localhost:8000/health', timeout=2)
        if response.status_code == 200:
            print("✅ Safefarm API is running on http://localhost:8000")
            return True
    except:
        pass
    
    print("⚠️ Safefarm API is not running. Please start it with: python safefarm_api.py")
    return False

def start_ui_server(port=3000, auto_open=True):
    """Start the Safefarm UI web server"""
    
    # Change to the directory containing the HTML file
    os.chdir(Path(__file__).parent)
    
    # Check if HTML file exists
    html_file = "safefarm_web_ui.html"
    if not os.path.exists(html_file):
        print(f"❌ Error: {html_file} not found in {os.getcwd()}")
        print("Please make sure safefarm_web_ui.html is in the same directory as this script.")
        return
    
    print("🌱 SAFEFARM UI WEB SERVER")
    print("=" * 50)
    print(f"📁 Serving files from: {os.getcwd()}")
    print(f"🌐 UI Server starting on: http://localhost:{port}")
    print(f"📄 Main page: http://localhost:{port}/{html_file}")
    
    # Check API status
    check_api_status()
    
    try:
        with socketserver.TCPServer(("", port), SafefarmHTTPRequestHandler) as httpd:
            print(f"🚀 Server successfully started on port {port}")
            
            if auto_open:
                # Open browser after a short delay
                def open_browser():
                    time.sleep(2)
                    url = f'http://localhost:{port}/{html_file}'
                    print(f"🔗 Opening browser: {url}")
                    try:
                        webbrowser.open(url)
                    except Exception as e:
                        print(f"⚠️ Could not open browser automatically: {e}")
                        print(f"Please manually open: {url}")
                
                threading.Thread(target=open_browser, daemon=True).start()
            
            print("\n💡 Instructions:")
            print("   1. Keep this terminal open to keep the server running")
            print("   2. Open your browser to: http://localhost:3000/safefarm_web_ui.html")
            print("   3. Make sure your API is running: python safefarm_api.py")
            print("   4. Press Ctrl+C to stop the server")
            print("\n" + "=" * 50)
            
            # Start serving
            httpd.serve_forever()
            
    except OSError as e:
        if "Address already in use" in str(e):
            print(f"❌ Error: Port {port} is already in use.")
            print(f"Try a different port: python serve_ui.py --port {port + 1}")
        else:
            print(f"❌ Error starting server: {e}")
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

def main():
    """Main function with command line argument parsing"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Safefarm UI Web Server')
    parser.add_argument('--port', '-p', type=int, default=3000, 
                       help='Port number for the web server (default: 3000)')
    parser.add_argument('--no-browser', action='store_true', 
                       help='Do not automatically open browser')
    
    args = parser.parse_args()
    
    # Start the server
    start_ui_server(port=args.port, auto_open=not args.no_browser)

if __name__ == "__main__":
    main()