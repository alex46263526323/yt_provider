from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import aiohttp
from music_assistant_models.config_entries import ConfigEntry, ConfigValueType
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    EventType,
    ImageType,
    MediaType,
    ProviderFeature,
    StreamType,
)
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import (
    Album,
    Artist,
    AudioFormat,
    MediaItemImage,
    Playlist,
    ProviderMapping,
    SearchResults,
    Track,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.event import MassEvent
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant

DEFAULT_HUB_URL = "http://192.168.8.99:5000"
CONF_HUB_URL = "hub_url"

SUPPORTED_FEATURES = {
    ProviderFeature.SEARCH,
    ProviderFeature.ARTIST_ALBUMS,
    ProviderFeature.ARTIST_TOPTRACKS,
}

# --- Synchronisation bibliothèque -> hub ---
PAGE_SIZE = 500
SYNC_POLL_INTERVAL = 120  # secondes : filet de sécurité si aucun événement n'arrive
SYNC_DEBOUNCE = 3  # secondes : regroupe les rafales d'événements (ajout de tout un album...)
SYNC_MIN_INTERVAL = 10  # secondes entre deux lectures complètes de la bibliothèque
SYNC_HEARTBEAT = 600  # renvoie l'état même inchangé (le hub en a besoin pour son délai de grâce)

# --- Correspondance format hub -> MA ---
CONTAINER_TYPES = {
    "ogg": ContentType.OGG,
    "m4a": ContentType.M4A,
    "flac": ContentType.FLAC,
}  # webm/matroska : UNKNOWN, ffmpeg détecte le conteneur
CODEC_TYPES = {
    "opus": ContentType.OPUS,
    "aac": ContentType.AAC,
    "flac": ContentType.FLAC,
    "vorbis": ContentType.VORBIS,
}


async def setup(
    mass: MusicAssistant,
    manifest: ProviderManifest,
    config: ProviderConfig,
) -> YTMusicHubGatewayProvider:
    """Initialise la passerelle vers YT Music Hub."""
    return YTMusicHubGatewayProvider(mass, manifest, config, SUPPORTED_FEATURES)


class YTMusicHubGatewayProvider(MusicProvider):
    """Passerelle légère Music Assistant -> service Ubuntu YT Music Hub."""

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature],
    ) -> None:
        super().__init__(mass, manifest, config, supported_features)
        self._session: aiohttp.ClientSession | None = None
        self._sync_task: asyncio.Task[None] | None = None
        self._unsub_events: Any = None
        self._sync_requested = asyncio.Event()
        self._last_digest: str | None = None
        self._last_post = 0.0
        self._last_sync = 0.0

    @property
    def hub_url(self) -> str:
        raw = str(self.config.get_value(CONF_HUB_URL) or DEFAULT_HUB_URL).strip()
        return raw.rstrip("/")

    async def handle_async_init(self) -> None:
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20, connect=5))
        # un ajout/retrait en bibliothèque ou playlist déclenche une synchro quasi immédiate
        self._unsub_events = self.mass.subscribe(
            self._on_library_event,
            (
                EventType.MEDIA_ITEM_ADDED,
                EventType.MEDIA_ITEM_UPDATED,
                EventType.MEDIA_ITEM_DELETED,
            ),
        )
        self._sync_task = asyncio.create_task(self._sync_loop())

    async def unload(self, is_removed: bool = False) -> None:
        if self._unsub_events:
            self._unsub_events()
            self._unsub_events = None
        if self._sync_task and not self._sync_task.done():
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
        if self._session and not self._session.closed:
            await self._session.close()
        await super().unload(is_removed)

    async def get_config_entries(
        self,
        action: str | None = None,
        values: dict[str, ConfigValueType] | None = None,
    ) -> tuple[ConfigEntry, ...]:
        return (
            ConfigEntry(
                key=CONF_HUB_URL,
                type=ConfigEntryType.STRING,
                label="URL du serveur YT Music Hub (Ubuntu)",
                default_value=DEFAULT_HUB_URL,
                required=True,
            ),
        )

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=20, connect=5)
            )
        return self._session

    async def _get_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {}
        if timeout:
            kwargs["timeout"] = aiohttp.ClientTimeout(total=timeout, connect=5)
        try:
            async with self._ensure_session().get(
                f"{self.hub_url}{path}", params=params, **kwargs
            ) as resp:
                if resp.status == 204 or resp.status >= 400:
                    self.logger.debug("Hub GET %s -> HTTP %s", path, resp.status)
                    return None
                return await resp.json(content_type=None)
        except Exception as err:  # noqa: BLE001
            self.logger.debug("Hub GET %s impossible : %s", path, err)
            return None

    async def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        try:
            async with self._ensure_session().post(f"{self.hub_url}{path}", json=payload) as resp:
                if resp.status == 204 or resp.status >= 400:
                    self.logger.warning("Hub POST %s -> HTTP %s", path, resp.status)
                    return None
                return await resp.json(content_type=None)
        except Exception as err:  # noqa: BLE001
            self.logger.warning("Hub POST %s impossible : %s", path, err)
            return None

    # --- EXTRACTION D'IDENTIFIANTS & SYNCHRONISATION ---
    def _extract_own_video_id(self, item: Any) -> str | None:
        """video_id YouTube d'un élément MA (élément direct du provider ou item de bibliothèque)."""
        if item is None:
            return None
        if getattr(item, "provider", None) == self.instance_id and getattr(item, "item_id", None):
            return str(item.item_id)
        for m in getattr(item, "provider_mappings", None) or ():
            if getattr(m, "provider_instance", None) == self.instance_id and getattr(
                m, "item_id", None
            ):
                return str(m.item_id)
        return None

    def _playlist_may_contain_own_tracks(self, playlist: Any) -> bool:
        """Évite de lire les playlists d'autres services (Spotify...) à chaque synchro."""
        mappings = getattr(playlist, "provider_mappings", None) or ()
        if not mappings:
            return True
        return any(
            getattr(m, "provider_instance", None) == self.instance_id
            or getattr(m, "provider_domain", None) == "builtin"
            for m in mappings
        )

    async def _collect_all_marked_tracks(self) -> tuple[list[str], list[str]] | None:
        """Lit la bibliothèque MA. Retourne None au moindre doute (jamais une liste partielle).

        Les « likes » ne sont pas lus : dans MA dev ils sont par utilisateur et invisibles
        pour un appel interne. Un like exige de toute façon que le son soit en bibliothèque.
        """
        music = self.mass.music
        library_ids: set[str] = set()
        playlist_ids: set[str] = set()
        try:
            offset = 0
            while True:
                page = await music.tracks.library_items(
                    provider=self.instance_id, limit=PAGE_SIZE, offset=offset
                )
                for item in page:
                    if vid := self._extract_own_video_id(item):
                        library_ids.add(vid)
                if len(page) < PAGE_SIZE:
                    break
                offset += PAGE_SIZE

            playlists: list[Any] = []
            offset = 0
            while True:
                page = await music.playlists.library_items(limit=PAGE_SIZE, offset=offset)
                playlists.extend(page)
                if len(page) < PAGE_SIZE:
                    break
                offset += PAGE_SIZE

            for pl in playlists:
                if not self._playlist_may_contain_own_tracks(pl):
                    continue
                for track in await music.playlists.tracks(pl.item_id, pl.provider, limit=0):
                    if getattr(track, "media_type", None) != MediaType.TRACK:
                        continue
                    if vid := self._extract_own_video_id(track):
                        playlist_ids.add(vid)
        except Exception as err:  # noqa: BLE001
            self.logger.warning(
                "Lecture de la bibliothèque impossible, synchro ignorée (le cache du hub "
                "reste intact) : %s",
                err,
            )
            return None
        return sorted(library_ids), sorted(playlist_ids)

    async def sync_marked_state(self) -> bool:
        collected = await self._collect_all_marked_tracks()
        if collected is None:
            return False
        library_ids, playlist_ids = collected
        payload = {
            "complete": True,
            "library": library_ids,
            "liked": [],
            "playlists": playlist_ids,
        }
        digest = hashlib.sha1(  # noqa: S324 - simple empreinte de changement
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        now = time.monotonic()
        if digest == self._last_digest and now - self._last_post < SYNC_HEARTBEAT:
            return True
        if await self._post_json("/library/sync", payload) is None:
            return False
        self._last_digest = digest
        self._last_post = now
        return True

    async def _on_library_event(self, event: MassEvent) -> None:
        media_type = getattr(getattr(event, "data", None), "media_type", None)
        if media_type is None or media_type in (MediaType.TRACK, MediaType.PLAYLIST):
            self._sync_requested.set()

    async def _sync_loop(self) -> None:
        await asyncio.sleep(2)
        while True:
            wait = SYNC_MIN_INTERVAL - (time.monotonic() - self._last_sync)
            if wait > 0:
                await asyncio.sleep(wait)
            self._sync_requested.clear()
            self._last_sync = time.monotonic()
            try:
                await self.sync_marked_state()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                self.logger.exception("Erreur inattendue pendant la synchro avec le hub")
            try:
                await asyncio.wait_for(self._sync_requested.wait(), timeout=SYNC_POLL_INTERVAL)
                await asyncio.sleep(SYNC_DEBOUNCE)
            except asyncio.TimeoutError:
                pass

    # --- HELPERS MODÈLES ---
    def _mapping(self, item_id: str) -> set[ProviderMapping]:
        return {
            ProviderMapping(
                item_id=str(item_id),
                provider_domain=self.domain,
                provider_instance=self.instance_id,
            )
        }

    def _images(self, thumb_url: str | None) -> list[MediaItemImage]:
        if thumb_url:
            return [
                MediaItemImage(
                    type=ImageType.THUMB,
                    path=str(thumb_url),
                    provider=self.instance_id,
                    remotely_accessible=True,
                )
            ]
        return []

    def _parse_artist(self, name: str | None, thumb_url: str | None = None) -> Artist:
        clean_name = (name or "Artiste inconnu").strip()
        art = Artist(
            item_id=clean_name,
            provider=self.instance_id,
            name=clean_name,
            provider_mappings=self._mapping(clean_name),
        )
        imgs = self._images(thumb_url)
        if imgs:
            art.metadata.images = imgs
        return art

    def _parse_track(self, raw: dict[str, Any], fallback_artist: str = "Artiste inconnu") -> Track | None:
        vid = str(raw.get("video_id") or "").strip()
        if not vid:
            return None
        title = str(raw.get("title") or "Titre inconnu").strip()
        duration = float(raw.get("duration") or 0.0)
        if duration <= 0:
            duration = 0.0

        artists = [
            self._parse_artist(str(a["name"]))
            for a in (raw.get("artists") or [])
            if isinstance(a, dict) and a.get("name")
        ] or [self._parse_artist(fallback_artist)]

        track = Track(
            item_id=vid,
            provider=self.instance_id,
            name=title,
            duration=duration,
            provider_mappings=self._mapping(vid),
        )
        track.artists = artists
        imgs = self._images(raw.get("thumbnail"))
        if imgs:
            track.metadata.images = imgs
        return track

    # --- CATALOGUE ---
    async def search(
        self,
        search_query: str,
        media_types: list[MediaType] | None = None,
        limit: int = 25,
    ) -> SearchResults:
        types = set(
            media_types
            or [MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK, MediaType.PLAYLIST]
        )
        type_map = {
            MediaType.ARTIST: "artist",
            MediaType.ALBUM: "album",
            MediaType.TRACK: "track",
            MediaType.PLAYLIST: "playlist",
        }
        requested = [type_map[t] for t in types if t in type_map] or ["artist", "album", "track", "playlist"]

        data = await self._get_json(
            "/search",
            params={"q": search_query, "types": ",".join(requested), "limit": limit},
        )
        if not isinstance(data, dict):
            return SearchResults()

        artists = [
            self._parse_artist(str(it["name"]), it.get("thumbnail"))
            for it in (data.get("artists") or [])
            if isinstance(it, dict) and it.get("name")
        ]
        albums: list[Album] = []
        for it in data.get("albums") or []:
            if not isinstance(it, dict):
                continue
            bid = str(it.get("browse_id") or "").strip()
            title = str(it.get("title") or "").strip()
            if bid and title:
                alb = Album(
                    item_id=bid,
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                if it.get("artist"):
                    alb.artists = [self._parse_artist(str(it["artist"]))]
                imgs = self._images(it.get("thumbnail"))
                if imgs:
                    alb.metadata.images = imgs
                albums.append(alb)

        tracks = [
            parsed
            for it in (data.get("tracks") or [])
            if isinstance(it, dict) and (parsed := self._parse_track(it)) is not None
        ]

        playlists: list[Playlist] = []
        for it in data.get("playlists") or []:
            if not isinstance(it, dict):
                continue
            bid = str(it.get("browse_id") or "").strip()
            title = str(it.get("title") or "").strip()
            if bid and title:
                pl = Playlist(
                    item_id=bid,
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                imgs = self._images(it.get("thumbnail"))
                if imgs:
                    pl.metadata.images = imgs
                playlists.append(pl)

        return SearchResults(artists=artists, albums=albums, tracks=tracks, playlists=playlists)

    async def get_artist(self, prov_artist_id: str) -> Artist:
        data = await self._get_json(f"/artist/{quote(str(prov_artist_id), safe='')}")
        if isinstance(data, dict) and data.get("name"):
            art = self._parse_artist(str(data["name"]), data.get("thumbnail"))
            desc = data.get("description")
            if isinstance(desc, str) and desc.strip():
                art.metadata.description = desc.strip()
            return art
        return self._parse_artist(prov_artist_id)

    async def get_artist_albums(self, prov_artist_id: str) -> list[Album]:
        data = await self._get_json(f"/artist/{quote(str(prov_artist_id), safe='')}/albums")
        if not isinstance(data, list):
            return []
        albums: list[Album] = []
        for it in data:
            if not isinstance(it, dict):
                continue
            bid = str(it.get("browse_id") or "").strip()
            title = str(it.get("title") or "").strip()
            if bid and title:
                alb = Album(
                    item_id=bid,
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                if it.get("artist"):
                    alb.artists = [self._parse_artist(str(it["artist"]))]
                imgs = self._images(it.get("thumbnail"))
                if imgs:
                    alb.metadata.images = imgs
                albums.append(alb)
        return albums

    async def get_artist_toptracks(self, prov_artist_id: str) -> list[Track]:
        data = await self._get_json(f"/artist/{quote(str(prov_artist_id), safe='')}/toptracks")
        if not isinstance(data, list):
            return []
        return [
            parsed
            for it in data
            if isinstance(it, dict) and (parsed := self._parse_track(it, fallback_artist=prov_artist_id)) is not None
        ]

    async def get_album(self, prov_album_id: str) -> Album:
        data = await self._get_json(f"/album/{quote(str(prov_album_id), safe='')}")
        if isinstance(data, dict) and data.get("title"):
            alb = Album(
                item_id=str(prov_album_id),
                provider=self.instance_id,
                name=str(data["title"]),
                provider_mappings=self._mapping(str(prov_album_id)),
            )
            if data.get("artist"):
                alb.artists = [self._parse_artist(str(data["artist"]))]
            imgs = self._images(data.get("thumbnail"))
            if imgs:
                alb.metadata.images = imgs
            return alb
        return Album(
            item_id=str(prov_album_id),
            provider=self.instance_id,
            name="Album",
            provider_mappings=self._mapping(str(prov_album_id)),
        )

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        data = await self._get_json(f"/album/{quote(str(prov_album_id), safe='')}/tracks")
        if not isinstance(data, list):
            return []
        return [
            parsed
            for it in data
            if isinstance(it, dict) and (parsed := self._parse_track(it)) is not None
        ]

    async def get_playlist(self, prov_playlist_id: str) -> Playlist:
        data = await self._get_json(f"/playlist/{quote(str(prov_playlist_id), safe='')}")
        if isinstance(data, dict) and data.get("title"):
            pl = Playlist(
                item_id=str(prov_playlist_id),
                provider=self.instance_id,
                name=str(data["title"]),
                provider_mappings=self._mapping(str(prov_playlist_id)),
            )
            imgs = self._images(data.get("thumbnail"))
            if imgs:
                pl.metadata.images = imgs
            return pl
        return Playlist(
            item_id=str(prov_playlist_id),
            provider=self.instance_id,
            name="Playlist",
            provider_mappings=self._mapping(str(prov_playlist_id)),
        )

    async def get_playlist_tracks(self, prov_playlist_id: str) -> list[Track]:
        data = await self._get_json(f"/playlist/{quote(str(prov_playlist_id), safe='')}/tracks")
        if not isinstance(data, list):
            return []
        return [
            parsed
            for it in data
            if isinstance(it, dict) and (parsed := self._parse_track(it)) is not None
        ]

    async def get_track(self, prov_track_id: str) -> Track:
        data = await self._get_json(f"/track/{quote(str(prov_track_id), safe='')}")
        if isinstance(data, dict) and (parsed := self._parse_track(data)) is not None:
            return parsed
        return Track(
            item_id=str(prov_track_id),
            provider=self.instance_id,
            name=f"Titre {prov_track_id}",
            duration=0.0,
            provider_mappings=self._mapping(str(prov_track_id)),
        )

    def _audio_format_from_info(self, info: dict[str, Any]) -> AudioFormat:
        codec = str(info.get("codec") or "")
        container = str(info.get("container") or "")
        default_rate = 48000 if codec == "opus" else 44100
        return AudioFormat(
            content_type=CONTAINER_TYPES.get(container, ContentType.UNKNOWN),
            codec_type=CODEC_TYPES.get(codec, ContentType.UNKNOWN),
            sample_rate=int(info.get("sample_rate") or default_rate),
            channels=int(info.get("channels") or 2),
            bit_rate=int(info["bit_rate"]) if info.get("bit_rate") else None,
        )

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Décrit le flux du hub. Il est TOUJOURS seekable (HTTP Range), téléchargé ou non."""
        vid = str(item_id).strip()
        info = await self._get_json(
            f"/stream_info/{quote(vid, safe='')}",
            timeout=45,  # la résolution yt-dlp d'un son non téléchargé peut prendre quelques secondes
        )
        if not isinstance(info, dict):
            msg = f"Son {vid} introuvable, ou hub YT Music injoignable ({self.hub_url})"
            raise MediaNotFoundError(msg)

        ready = bool(info.get("ready"))
        duration = float(info.get("duration") or 0.0)
        return StreamDetails(
            provider=self.instance_id,
            item_id=vid,
            media_type=media_type,
            audio_format=self._audio_format_from_info(info),
            stream_type=StreamType.HTTP,
            path=f"{self.hub_url}/stream/{quote(vid, safe='')}",
            duration=duration or None,
            # allow_seek est l'interrupteur côté serveur MA : sans lui toute reprise après
            # pause ou tout seek est ramené à 0 ("seeking is not possible on this stream!").
            allow_seek=True,
            can_seek=True,
            # un son non téléchargé arrive d'YouTube au rythme de la lecture : MA doit alors
            # seeker à la source (requête Range) au lieu de pré-lire jusqu'à la position
            is_realtime=not ready,
        )
