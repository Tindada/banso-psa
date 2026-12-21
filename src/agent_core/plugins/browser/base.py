from pydantic import BaseModel, Field


class Observation(BaseModel):
    url: str = ""
    title: str = ""
    snapshot: str = ""
    raw_length: int = 0
    truncated: bool = False
    tabs: list[str] = Field(default_factory=list)

    def render(self) -> str:
        lines = [f"URL: {self.url or '(blank)'}", f"Title: {self.title or '(none)'}"]
        if self.tabs:
            lines.append("Open Tabs:")
            lines.extend(f"- {tab}" for tab in self.tabs)
        lines.extend(["Accessibility Snapshot:", self.snapshot])
        return "\n".join(lines)
