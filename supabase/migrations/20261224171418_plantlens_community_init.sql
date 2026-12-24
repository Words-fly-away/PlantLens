-- PlantLens F10 public observations + F11 tag chat + UGC reports (Supabase Realtime)
-- Applied to project jkgrptiqdjdmjzayeayt (ap-northeast-1).
-- Anonymous visitors (publishable key) may only SELECT visible rows and INSERT new visible rows.
-- Reports are insert-only (not readable by the public). Moderation is done with the service role / dashboard.

create table public.observations (
  id uuid primary key default gen_random_uuid(),
  author text not null check (char_length(author) between 1 and 40),
  species text not null check (char_length(species) between 1 and 60),
  city text not null check (char_length(city) between 1 and 40),
  season text not null check (char_length(season) between 1 and 20),
  note text not null check (char_length(note) between 1 and 400),
  status text not null default 'visible' check (status in ('visible','hidden')),
  created_at timestamptz not null default now()
);
create index observations_status_created_idx on public.observations (status, created_at desc);

create table public.chat_messages (
  id uuid primary key default gen_random_uuid(),
  room_tag text not null check (char_length(room_tag) between 1 and 40),
  author text not null check (char_length(author) between 1 and 40),
  content text not null check (char_length(content) between 1 and 300),
  status text not null default 'visible' check (status in ('visible','hidden')),
  created_at timestamptz not null default now()
);
create index chat_messages_room_created_idx on public.chat_messages (room_tag, created_at desc) where status = 'visible';

create table public.ugc_reports (
  id uuid primary key default gen_random_uuid(),
  target_type text not null check (target_type in ('observation','message')),
  target_id uuid not null,
  reporter text not null check (char_length(reporter) between 1 and 40),
  reason text not null check (char_length(reason) between 1 and 200),
  status text not null default 'pending' check (status in ('pending','resolved','rejected')),
  created_at timestamptz not null default now()
);
create index ugc_reports_target_idx on public.ugc_reports (target_type, target_id);

alter table public.observations enable row level security;
alter table public.chat_messages enable row level security;
alter table public.ugc_reports enable row level security;

grant select, insert on public.observations to anon, authenticated;
grant select, insert on public.chat_messages to anon, authenticated;
grant insert on public.ugc_reports to anon, authenticated;

create policy "observations_public_read" on public.observations for select to anon, authenticated using (status = 'visible');
create policy "observations_public_insert" on public.observations for insert to anon, authenticated with check (status = 'visible');
create policy "chat_public_read" on public.chat_messages for select to anon, authenticated using (status = 'visible');
create policy "chat_public_insert" on public.chat_messages for insert to anon, authenticated with check (status = 'visible');
create policy "reports_public_insert" on public.ugc_reports for insert to anon, authenticated with check (status = 'pending');

alter publication supabase_realtime add table public.observations, public.chat_messages;
