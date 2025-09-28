"""
Ternary Logic Framework
======================

Main entry point for the ternary logic research framework.
Provides demonstrations, API services, and research utilities.

This framework explores three-state logic systems as an alternative to 
traditional binary approaches in machine learning, with applications to
Generative Adversarial Networks, uncertainty quantification, and robust AI systems.
"""

import argparse
import sys
import time
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any
import json

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.progress import track
    from rich.prompt import Prompt, Confirm
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Note: Install 'rich' for enhanced display: uv add rich")

# Initialize console
console = Console() if RICH_AVAILABLE else None

def print_fancy(text: str, style: str = ""):
    """Print with Rich formatting if available, otherwise plain text"""
    if RICH_AVAILABLE and console:
        if style:
            console.print(text, style=style)
        else:
            console.print(text)
    else:
        print(text)

def show_welcome():
    """Display project welcome message"""
    if RICH_AVAILABLE and console:
        welcome_panel = Panel.fit(
            "[bold blue]🔺 Ternary Logic Framework[/bold blue]\n\n"
            "[green]Research Platform for Three-State Logic Systems[/green]\n"
            "[dim]Exploring uncertainty, robustness, and multi-valued reasoning[/dim]",
            border_style="blue",
            padding=(1, 2)
        )
        console.print(welcome_panel)
        console.print()
    else:
        print("=" * 60)
        print("🔺 TERNARY LOGIC FRAMEWORK")
        print("Research Platform for Three-State Logic Systems")
        print("Exploring uncertainty, robustness, and multi-valued reasoning")
        print("=" * 60)
        print()

def show_project_info():
    """Display project information and capabilities"""
    info = {
        "Framework": "Ternary Logic Research Platform",
        "Focus": "Three-state logic systems (False, Uncertain, True)",
        "Applications": "GANs, Uncertainty Quantification, Robust AI",
        "Distributions": "Gaussian & Cauchy analysis",
        "Structure": "Tree-based ternary data organization",
        "Status": "Active Research & Development"
    }
    
    if RICH_AVAILABLE and console:
        table = Table(title="Project Information")
        table.add_column("Component", style="cyan", no_wrap=True)
        table.add_column("Description", style="magenta")
        
        for key, value in info.items():
            table.add_row(key, value)
        
        console.print(table)
    else:
        print("PROJECT INFORMATION:")
        for key, value in info.items():
            print(f"  {key}: {value}")
    print()

def check_dependencies() -> Dict[str, Any]:
    """Verify all dependencies are installed and working"""
    print_fancy("🔍 Checking dependencies...", "yellow")
    
    dependencies = {
        "numpy": {"required": True, "status": "unknown", "version": None},
        "matplotlib": {"required": True, "status": "unknown", "version": None},
        "litestar": {"required": False, "status": "unknown", "version": None},
        "scikit-learn": {"required": False, "status": "unknown", "version": None},
        "httpx": {"required": False, "status": "unknown", "version": None},
        "rich": {"required": False, "status": "unknown", "version": None}
    }
    
    for dep_name, dep_info in dependencies.items():
        try:
            module = __import__(dep_name)
            dep_info["status"] = "available"
            if hasattr(module, '__version__'):
                version = module.__version__
                # Handle complex version objects by converting to string
                if hasattr(version, '__str__'):
                    dep_info["version"] = str(version)
                else:
                    dep_info["version"] = repr(version)
            else:
                dep_info["version"] = "Available"
        except ImportError:
            dep_info["status"] = "missing"
    
    return dependencies

def show_dependency_status():
    """Display dependency status"""
    deps = check_dependencies()
    
    if RICH_AVAILABLE and console:
        table = Table(title="Dependency Status")
        table.add_column("Package", style="cyan")
        table.add_column("Required", style="yellow")
        table.add_column("Status", style="green")
        table.add_column("Version", style="dim")
        
        for name, info in deps.items():
            status_style = "green" if info["status"] == "available" else "red"
            required = "Yes" if info["required"] else "No"
            status = "✓ Available" if info["status"] == "available" else "✗ Missing"
            version = str(info["version"]) if info["version"] else "Unknown"
            
            table.add_row(
                name,
                required,
                f"[{status_style}]{status}[/{status_style}]",
                version
            )
        
        console.print(table)
    else:
        print("DEPENDENCY STATUS:")
        for name, info in deps.items():
            required = "Required" if info["required"] else "Optional"
            status = "Available" if info["status"] == "available" else "Missing"
            version = f"v{info['version']}" if info["version"] else ""
            print(f"  {name}: {status} ({required}) {version}")
    
    print()

def run_demonstration():
    """Run the main ternary logic demonstration"""
    print_fancy("🎯 Running Ternary Logic Demonstration...", "green bold")
    
    try:
        # Import and run the main demo
        sys.path.append(str(Path(__file__).parent / "ternary_incremental"))
        from ternary_incremental.main import main as demo_main
        
        print_fancy("Executing distribution analysis and tree construction...", "blue")
        demo_main()
        
        print_fancy("✅ Demonstration completed successfully!", "green")
        
        # Check if plots were generated
        plots_dir = Path("plots")
        if plots_dir.exists():
            plot_files = list(plots_dir.glob("*.png"))
            if plot_files:
                print_fancy(f"📊 Generated {len(plot_files)} visualization(s) in plots/", "cyan")
                for plot_file in plot_files:
                    print(f"  - {plot_file.name}")
        
    except Exception as e:
        print_fancy(f"❌ Error running demonstration: {e}", "red")
        return False
    
    return True

def start_api_server(port: int = 8000, host: str = "127.0.0.1"):
    """Launch Litestar web API server"""
    print_fancy(f"🚀 Starting API server on {host}:{port}...", "blue bold")
    
    try:
        from litestar import Litestar, get, post
        from litestar.response import Template
        from litestar.static_files import StaticFilesConfig
        
        @get("/")
        async def index() -> dict:
            return {
                "message": "Ternary Logic Framework API",
                "version": "0.1.0",
                "endpoints": {
                    "/": "API information",
                    "/demo": "Run demonstration",
                    "/status": "System status",
                    "/health": "Health check"
                }
            }
        
        @get("/demo")
        async def api_demo() -> dict:
            try:
                # Run demo and capture results
                demo_result = run_demonstration()
                return {
                    "status": "success" if demo_result else "error",
                    "message": "Demonstration completed",
                    "timestamp": time.time()
                }
            except Exception as e:
                return {
                    "status": "error",
                    "message": f"Demo failed: {str(e)}",
                    "timestamp": time.time()
                }
        
        @get("/status")
        async def api_status() -> dict:
            deps = check_dependencies()
            return {
                "framework": "Ternary Logic Framework",
                "status": "running",
                "dependencies": deps,
                "timestamp": time.time()
            }
        
        @get("/health")
        async def health_check() -> dict:
            return {"status": "healthy", "timestamp": time.time()}
        
        # Create static files config for plots
        static_files_config = StaticFilesConfig(
            path="/plots", directories=["plots"]
        )
        
        app = Litestar(
            route_handlers=[index, api_demo, api_status, health_check],
            static_files_config=[static_files_config]
        )
        
        print_fancy(f"✅ API server ready at http://{host}:{port}", "green")
        print_fancy("Available endpoints:", "cyan")
        print("  - GET /         : API information")
        print("  - GET /demo     : Run demonstration")  
        print("  - GET /status   : System status")
        print("  - GET /health   : Health check")
        print("  - GET /plots/*  : Access generated plots")
        print()
        print_fancy("Press Ctrl+C to stop the server", "yellow")
        
        import uvicorn
        uvicorn.run(app, host=host, port=port)
        
    except ImportError:
        print_fancy("❌ Litestar not available. Install with: uv add litestar uvicorn", "red")
        return False
    except Exception as e:
        print_fancy(f"❌ Error starting API server: {e}", "red")
        return False

def run_benchmarks():
    """Run performance benchmarks"""
    print_fancy("📊 Running Performance Benchmarks...", "magenta bold")
    
    try:
        import numpy as np
        import time
        from ternary_incremental.main import TernaryTree, gaussian_distribution, cauchy_distribution
        
        benchmarks = {}
        
        # Benchmark 1: Tree insertion performance
        print_fancy("Testing ternary tree insertion...", "blue")
        tree = TernaryTree()
        samples = gaussian_distribution(0, 1, 1000)
        
        start_time = time.time()
        for sample in samples:
            tree.insert(sample)
        insertion_time = time.time() - start_time
        benchmarks["tree_insertion_1k"] = {
            "time": insertion_time,
            "samples": 1000,
            "rate": 1000 / insertion_time
        }
        
        # Benchmark 2: Distribution generation
        print_fancy("Testing distribution generation...", "blue")
        
        start_time = time.time()
        gaussian_samples = gaussian_distribution(0, 1, 10000)
        gaussian_time = time.time() - start_time
        
        start_time = time.time()
        cauchy_samples = cauchy_distribution(0, 1, 10000)
        cauchy_time = time.time() - start_time
        
        benchmarks["gaussian_generation_10k"] = {
            "time": gaussian_time,
            "samples": 10000,
            "rate": 10000 / gaussian_time
        }
        
        benchmarks["cauchy_generation_10k"] = {
            "time": cauchy_time,
            "samples": 10000,
            "rate": 10000 / cauchy_time
        }
        
        # Display results
        if RICH_AVAILABLE and console:
            table = Table(title="Performance Benchmarks")
            table.add_column("Test", style="cyan")
            table.add_column("Time (s)", style="green")
            table.add_column("Samples", style="yellow")
            table.add_column("Rate (ops/s)", style="magenta")
            
            for test_name, results in benchmarks.items():
                table.add_row(
                    test_name.replace("_", " ").title(),
                    f"{results['time']:.4f}",
                    str(results['samples']),
                    f"{results['rate']:.0f}"
                )
            
            console.print(table)
        else:
            print("BENCHMARK RESULTS:")
            for test_name, results in benchmarks.items():
                print(f"  {test_name}: {results['time']:.4f}s ({results['rate']:.0f} ops/s)")
        
        print_fancy("✅ Benchmarks completed!", "green")
        
        # Export results
        benchmark_file = Path("benchmark_results.json")
        with open(benchmark_file, "w") as f:
            json.dump(benchmarks, f, indent=2)
        print_fancy(f"📄 Results saved to {benchmark_file}", "cyan")
        
    except Exception as e:
        print_fancy(f"❌ Benchmark error: {e}", "red")

def export_documentation():
    """Generate/export documentation"""
    print_fancy("📚 Exporting Documentation...", "blue bold")
    
    try:
        doc_dir = Path("doc")
        export_dir = Path("exported_docs")
        export_dir.mkdir(exist_ok=True)
        
        if not doc_dir.exists():
            print_fancy("❌ Documentation directory not found", "red")
            return
        
        # Copy documentation files
        import shutil
        doc_files = list(doc_dir.glob("*.md"))
        
        for doc_file in doc_files:
            shutil.copy2(doc_file, export_dir / doc_file.name)
        
        # Copy README
        readme_file = Path("README.md")
        if readme_file.exists():
            shutil.copy2(readme_file, export_dir / "README.md")
        
        print_fancy(f"✅ Exported {len(doc_files) + 1} documentation files to exported_docs/", "green")
        
        # Create index
        index_content = f"""# Ternary Logic Framework - Documentation Export
        
Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}

## Available Documents

"""
        
        for doc_file in sorted(export_dir.glob("*.md")):
            index_content += f"- [{doc_file.stem.replace('_', ' ').title()}]({doc_file.name})\n"
        
        with open(export_dir / "index.md", "w") as f:
            f.write(index_content)
        
        print_fancy("📄 Created documentation index", "cyan")
        
    except Exception as e:
        print_fancy(f"❌ Export error: {e}", "red")

def run_interactive_demo():
    """Interactive demonstration menu"""
    while True:
        print_fancy("\n🎯 Interactive Demo Menu", "blue bold")
        print("1. Show project information")
        print("2. Check dependencies")  
        print("3. Run ternary logic demonstration")
        print("4. Start API server")
        print("5. Run benchmarks")
        print("6. Export documentation")
        print("0. Exit")
        
        if RICH_AVAILABLE:
            choice = Prompt.ask("\nSelect an option", choices=["0", "1", "2", "3", "4", "5", "6"])
        else:
            choice = input("\nSelect an option (0-6): ").strip()
        
        if choice == "0":
            print_fancy("👋 Goodbye!", "green")
            break
        elif choice == "1":
            show_project_info()
        elif choice == "2":
            show_dependency_status()
        elif choice == "3":
            run_demonstration()
        elif choice == "4":
            if RICH_AVAILABLE:
                port = Prompt.ask("API server port", default="8000")
                try:
                    port = int(port)
                except ValueError:
                    port = 8000
            else:
                port = 8000
            start_api_server(port=port)
        elif choice == "5":
            run_benchmarks()
        elif choice == "6":
            export_documentation()
        else:
            print_fancy("❌ Invalid choice. Please select 0-6.", "red")

def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(
        description="Ternary Logic Framework - Research Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Interactive demo menu
  python main.py --demo             # Run ternary logic demonstration  
  python main.py --api              # Start web API server
  python main.py --api --port 9000  # Start API on custom port
  python main.py --benchmark        # Run performance tests
  python main.py --docs             # Export documentation
  python main.py --info             # Show project information
  python main.py --check            # Check dependencies only
        """
    )
    
    parser.add_argument("--demo", action="store_true", 
                       help="Run ternary logic demonstration")
    parser.add_argument("--api", action="store_true",
                       help="Start web API server")
    parser.add_argument("--port", type=int, default=8000,
                       help="API server port (default: 8000)")
    parser.add_argument("--host", default="127.0.0.1",
                       help="API server host (default: 127.0.0.1)")
    parser.add_argument("--benchmark", action="store_true",
                       help="Run performance benchmarks") 
    parser.add_argument("--docs", action="store_true",
                       help="Export documentation")
    parser.add_argument("--info", action="store_true",
                       help="Show project information")
    parser.add_argument("--check", action="store_true",
                       help="Check dependencies")
    parser.add_argument("--quiet", action="store_true",
                       help="Suppress welcome message")
    
    args = parser.parse_args()
    
    # Show welcome unless quiet mode or specific commands
    if not args.quiet and not any([args.demo, args.api, args.benchmark, args.docs, args.info, args.check]):
        show_welcome()
    
    # Execute specific commands
    if args.info:
        show_project_info()
    
    if args.check:
        show_dependency_status()
    
    if args.demo:
        run_demonstration()
        
    if args.api:
        start_api_server(port=args.port, host=args.host)
        
    if args.benchmark:
        run_benchmarks()
        
    if args.docs:
        export_documentation()
    
    # If no specific commands, run interactive mode
    if not any([args.demo, args.api, args.benchmark, args.docs, args.info, args.check]):
        run_interactive_demo()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print_fancy("\n\n👋 Interrupted by user. Goodbye!", "yellow")
        sys.exit(0)
    except Exception as e:
        print_fancy(f"\n❌ Unexpected error: {e}", "red")
        sys.exit(1)
