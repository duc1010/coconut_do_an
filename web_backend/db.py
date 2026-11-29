import os
from pathlib import Path
from datetime import datetime, timezone
from sqlalchemy import create_engine, String, Text, Float, Boolean, Integer, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

ROOT=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get("COCONUT_WEB_DATA",str(ROOT/"outputs"/"web"))).resolve()
DATA.mkdir(parents=True,exist_ok=True)
URL=os.environ.get("DATABASE_URL","sqlite:///"+(DATA/"web.db").as_posix())
engine=create_engine(URL,connect_args={"check_same_thread":False} if URL.startswith("sqlite") else {},pool_pre_ping=True)
Session=sessionmaker(engine,expire_on_commit=False)
def now():
    return datetime.now(timezone.utc).isoformat()
class Base(DeclarativeBase): pass
class Job(Base):
    __tablename__="jobs"
    id:Mapped[str]=mapped_column(String(40),primary_key=True)
    filename:Mapped[str]=mapped_column(String(255))
    status:Mapped[str]=mapped_column(String(20),default="queued",index=True)
    stage:Mapped[str]=mapped_column(String(80),default="queued")
    created_at:Mapped[str]=mapped_column(String(40),default=now)
    started_at:Mapped[str|None]=mapped_column(String(40),nullable=True)
    finished_at:Mapped[str|None]=mapped_column(String(40),nullable=True)
    bunch_context:Mapped[bool]=mapped_column(Boolean,default=False)
    confidence:Mapped[float]=mapped_column(Float,default=.25)
    error:Mapped[str|None]=mapped_column(Text,nullable=True)
class Review(Base):
    __tablename__="reviews"
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    job_id:Mapped[str|None]=mapped_column(ForeignKey("jobs.id"),nullable=True)
    kind:Mapped[str]=mapped_column(String(30))
    payload:Mapped[str]=mapped_column(Text)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
def init():
    Base.metadata.create_all(engine)
def run_dir(jid):
    return ROOT/"outputs"/"pipeline_v3"/jid
