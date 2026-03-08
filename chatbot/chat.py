from langchain_mistralai.chat_models import ChatMistralAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.text import Text
from rich.prompt import Prompt
from rich.rule import Rule
from rich.live import Live
from rich.spinner import Spinner
from rich.columns import Columns
from rich.table import Table
from rich import box
from rich.align import Align
from rich.padding import Padding
from datetime import datetime
import sys
import os

load_dotenv()

# ─────────────────────────────────────────
#  CONSOLE & MODEL
# ─────────────────────────────────────────
console = Console(highlight=False)

model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=1
)

history = [
    SystemMessage(content=(
        "You are ARIA — an extraordinarily intelligent AI assistant. "
        "Be insightful, articulate, and precise. "
        "Use markdown formatting in your responses when it improves clarity: "
        "use **bold** for key terms, `code` for inline code, and code blocks for longer code. "
        "Keep a professional yet approachable tone."
    ))
]

# ─────────────────────────────────────────
#  THEME COLORS
# ─────────────────────────────────────────
CLR_ACCENT    = "#7b6ef6"
CLR_ACCENT2   = "#a78bfa"
CLR_GOLD      = "#e8c97a"
CLR_TEAL      = "#22d3ee"
CLR_DIM       = "#4b5563"
CLR_USER_BG   = "#1e1b2e"
CLR_AI_BG     = "#0f1117"
CLR_SUCCESS   = "#22c55e"
CLR_ERROR     = "#ef4444"
CLR_BORDER    = "#2d2d3a"

msg_count     = 0
session_start = datetime.now()

# ─────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────

def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def format_elapsed():
    delta = datetime.now() - session_start
    m, s  = divmod(int(delta.total_seconds()), 60)
    h, m  = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def print_header():
    console.print()

    # top decorative rule
    console.rule(style=CLR_BORDER)

    # big ARIA title
    title = Text()
    title.append("  ◈  ", style=f"bold {CLR_ACCENT2}")
    title.append("A", style=f"bold {CLR_ACCENT2}")
    title.append("R", style=f"bold {CLR_GOLD}")
    title.append("I", style=f"bold {CLR_ACCENT2}")
    title.append("A", style=f"bold {CLR_GOLD}")
    title.append("  ", style="")
    title.append("Artificial Reasoning & Intelligence Assistant", style=f"dim {CLR_DIM}")
    title.append("  ◈", style=f"bold {CLR_ACCENT2}")

    console.print(Align.center(title))

    # subtitle line
    sub = Text()
    sub.append("  Powered by  ", style=f"dim {CLR_DIM}")
    sub.append("Mistral AI", style=f"{CLR_TEAL}")
    sub.append("  ·  ", style=f"dim {CLR_DIM}")
    sub.append("mistral-small-2506", style=f"italic {CLR_DIM}")
    sub.append("  ·  ", style=f"dim {CLR_DIM}")
    sub.append("LangChain", style=f"{CLR_ACCENT}")
    console.print(Align.center(sub))

    console.rule(style=CLR_BORDER)
    console.print()


def print_stats_bar():
    stats = Table.grid(padding=(0, 2))
    stats.add_column(justify="left")
    stats.add_column(justify="center")
    stats.add_column(justify="right")

    left = Text()
    left.append("● ", style=CLR_SUCCESS)
    left.append("Online", style=f"bold {CLR_SUCCESS}")
    left.append("  |  Session: ", style=f"dim {CLR_DIM}")
    left.append(format_elapsed(), style=CLR_TEAL)

    center = Text()
    center.append("msgs: ", style=f"dim {CLR_DIM}")
    center.append(str(msg_count), style=f"bold {CLR_ACCENT2}")

    right = Text()
    right.append("type ", style=f"dim {CLR_DIM}")
    right.append("/help", style=f"bold {CLR_GOLD}")
    right.append(" for commands", style=f"dim {CLR_DIM}")

    stats.add_row(left, center, right)

    console.print(
        Panel(stats, border_style=CLR_BORDER, padding=(0, 1)),
        style="on #07080f"
    )
    console.print()


def print_help():
    table = Table(
        box=box.SIMPLE,
        border_style=CLR_BORDER,
        show_header=True,
        header_style=f"bold {CLR_ACCENT2}",
        title=f"[bold {CLR_GOLD}]Commands[/]",
        title_justify="left",
        padding=(0, 2),
    )
    table.add_column("Command", style=f"bold {CLR_TEAL}", width=14)
    table.add_column("Description", style=f"{CLR_DIM}")

    cmds = [
        ("/help",    "Show this help panel"),
        ("/clear",   "Clear screen and restart display"),
        ("/history", "Show conversation history summary"),
        ("/reset",   "Reset conversation (clear all memory)"),
        ("/model",   "Show model information"),
        ("/exit",    "Exit ARIA"),
        ("0",        "Also exits ARIA"),
    ]
    for cmd, desc in cmds:
        table.add_row(cmd, desc)

    console.print(Padding(table, (0, 0, 1, 0)))


def print_history_summary():
    if len(history) <= 1:
        console.print(f"[dim {CLR_DIM}]  No conversation history yet.[/]\n")
        return

    table = Table(
        box=box.SIMPLE_HEAVY,
        border_style=CLR_BORDER,
        show_header=True,
        header_style=f"bold {CLR_ACCENT2}",
        title=f"[bold {CLR_GOLD}]Conversation History[/]",
        title_justify="left",
        padding=(0, 2),
    )
    table.add_column("#",    style=f"dim {CLR_DIM}", width=4, justify="right")
    table.add_column("Role", width=8)
    table.add_column("Preview", style=f"dim {CLR_DIM}")

    for i, msg in enumerate(history[1:], 1):
        if isinstance(msg, HumanMessage):
            role = Text("You", style=f"bold {CLR_ACCENT2}")
        else:
            role = Text("ARIA", style=f"bold {CLR_GOLD}")
        preview = msg.content[:80].replace("\n", " ") + ("…" if len(msg.content) > 80 else "")
        table.add_row(str(i), role, preview)

    console.print(Padding(table, (0, 0, 1, 0)))


def print_model_info():
    info = Table.grid(padding=(0, 2))
    info.add_column(style=f"dim {CLR_DIM}", width=20)
    info.add_column(style=f"bold {CLR_TEAL}")

    rows = [
        ("Model",        "mistral-small-2506"),
        ("Provider",     "Mistral AI"),
        ("Temperature",  "1.0"),
        ("Memory",       "Full conversation history"),
        ("Framework",    "LangChain"),
    ]
    for k, v in rows:
        info.add_row(k, v)

    console.print(
        Panel(
            info,
            title=f"[bold {CLR_GOLD}]Model Information[/]",
            border_style=CLR_BORDER,
            padding=(1, 2),
        )
    )
    console.print()


def print_user_bubble(text: str):
    console.print()
    label = Text()
    label.append("  You", style=f"bold {CLR_ACCENT2}")
    label.append(f"  {datetime.now().strftime('%H:%M')}", style=f"dim {CLR_DIM}")
    console.print(label)

    console.print(
        Panel(
            Text(text, style="white"),
            border_style=CLR_ACCENT,
            padding=(0, 2),
            box=box.ROUNDED,
        )
    )


def print_ai_bubble(text: str):
    label = Text()
    label.append("  ◈ ARIA", style=f"bold {CLR_GOLD}")
    label.append(f"  {datetime.now().strftime('%H:%M')}", style=f"dim {CLR_DIM}")
    console.print(label)

    try:
        content = Markdown(text)
    except Exception:
        content = Text(text, style="white")

    console.print(
        Panel(
            content,
            border_style=CLR_GOLD,
            padding=(0, 2),
            box=box.ROUNDED,
        )
    )
    console.print()


def thinking_spinner():
    return Spinner("dots2", text=Text("  ARIA is thinking…", style=f"italic {CLR_DIM}"), style=CLR_ACCENT)


def handle_command(cmd: str) -> bool:
    """Returns True if command was handled, False if it's a regular message."""
    cmd = cmd.strip().lower()

    if cmd in ("0", "/exit", "/quit"):
        console.print()
        console.rule(style=CLR_BORDER)
        bye = Text()
        bye.append("  ◈ ", style=f"bold {CLR_ACCENT2}")
        bye.append("Goodbye. Until next time.", style=f"italic {CLR_GOLD}")
        console.print(Align.center(bye))
        console.rule(style=CLR_BORDER)
        console.print()
        sys.exit(0)

    elif cmd == "/help":
        print_help()
        return True

    elif cmd == "/clear":
        clear_screen()
        print_header()
        print_stats_bar()
        return True

    elif cmd == "/history":
        print_history_summary()
        return True

    elif cmd == "/reset":
        history.clear()
        history.append(SystemMessage(content=(
            "You are ARIA — an extraordinarily intelligent AI assistant. "
            "Be insightful, articulate, and precise. "
            "Use markdown formatting when it improves clarity."
        )))
        console.print(
            Panel(
                Text("  Conversation memory cleared. Starting fresh.", style=CLR_SUCCESS),
                border_style=CLR_SUCCESS,
                padding=(0, 1),
                box=box.ROUNDED,
            )
        )
        console.print()
        return True

    elif cmd == "/model":
        print_model_info()
        return True

    return False


# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────

def main():
    global msg_count

    clear_screen()
    print_header()
    print_stats_bar()

    # Welcome message
    console.print(
        Padding(
            Text(
                "  Hello! I'm ARIA. Ask me anything — I remember our entire conversation.\n"
                "  Type /help for available commands.",
                style=f"dim {CLR_DIM}"
            ),
            (0, 0, 1, 0)
        )
    )

    while True:
        try:
            # ── Prompt ──
            prompt_text = Text()
            prompt_text.append("\n  ❯ ", style=f"bold {CLR_ACCENT2}")

            user_input = console.input(str(prompt_text)).strip()

            if not user_input:
                continue

            # ── Commands ──
            if user_input.startswith("/") or user_input == "0":
                handle_command(user_input)
                continue

            # ── User bubble ──
            print_user_bubble(user_input)

            # ── Add to history ──
            history.append(HumanMessage(content=user_input))
            msg_count += 1

            # ── Call model with spinner ──
            with Live(thinking_spinner(), console=console, refresh_per_second=10):
                response = model.invoke(history)

            ai_text = response.content

            # ── Add AI response to history ──
            history.append(AIMessage(content=ai_text))
            msg_count += 1

            # ── AI bubble ──
            print_ai_bubble(ai_text)

            # ── Update stats every 4 messages ──
            if msg_count % 4 == 0:
                print_stats_bar()

        except KeyboardInterrupt:
            handle_command("0")

        except Exception as e:
            console.print(
                Panel(
                    Text(f"  Error: {str(e)}", style=CLR_ERROR),
                    border_style=CLR_ERROR,
                    padding=(0, 1),
                    box=box.ROUNDED,
                )
            )
            console.print()


if __name__ == "__main__":
    main()