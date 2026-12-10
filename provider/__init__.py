from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, AsyncGenerator
from urllib.parse import quote

import aiohttp
from music_assistant_models.config_entries import ConfigEntry, ConfigValueType
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    ImageType,
    MediaType,
    ProviderFeature,
    StreamType,
)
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
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant

DEFAULT_HUB_URL = "http://192.168.8.99:5000"
CONF_HUB_URL = "hub_url"

SUPPORTED_FEATURES = {
    ProviderFeature.SEARCH,
    ProviderFeature.ARTIST_ALBUMS,
    ProviderFeature.ARTIST_TOPTRACKS,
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

    @property
    def hub_url(self) -> str:
        raw = str(self.config.get_value(CONF_HUB_URL) or DEFAULT_HUB_URL).strip()
        return raw.rstrip("/")

    async def handle_async_init(self) -> None:
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20, connect=5))
        self._sync_task = asyncio.create_task(self._continuous_sync_loop())

    async def unload(self, is_removed: bool = False) -> None:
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

    async def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20, connect=5))
        try:
            async with self._session.get(f"{self.hub_url}{path}", params=params) as resp:
                if resp.status == 204 or resp.status >= 400:
                    return None
                return await resp.json(content_type=None)
        except Exception:
            return None

    async def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20, connect=5))
        try:
            async with self._session.post(f"{self.hub_url}{path}", json=payload) as resp:
                if resp.status == 204 or resp.status >= 400:
                    return None
                return await resp.json(content_type=None)
        except Exception:
            return None

    # --- EXTRACTION D'IDENTIFIANTS & SYNCHRONISATION CONTINUE ---
    def _extract_own_video_id(self, item: Any) -> str | None:
        if item is None:
            return None
        prov_inst = getattr(item, "provider", None)
        item_id = getattr(item, "item_id", None)
        if prov_inst == self.instance_id and item_id:
            return str(item_id)
        for m in getattr(item, "provider_mappings", None) or ():
            if getattr(m, "provider_instance", None) == self.instance_id and getattr(m, "item_id", None):
                return str(m.item_id)
        return None

    def _iter_collection(self, obj: Any) -> list[Any]:
        if obj is None:
            return []
        if isinstance(obj, dict):
            return list(obj.values())
        if isinstance(obj, (list, set, tuple)):
            return list(obj)
        for attr in ("library_items", "_library_items", "items", "_items", "cache"):
            val = getattr(obj, attr, None)
            if isinstance(val, dict):
                return list(val.values())
            if isinstance(val, (list, set, tuple)):
                return list(val)
        return []

    # --- LECTURE RÉELLE DE LA BIBLIOTHÈQUE, LIKÉS ET PLAYLISTS ---
    async def _query_library_tracks(self, tracks_ctrl: Any) -> list[Any]:
        """Récupère les pistes de la bibliothèque via les méthodes publiques de Music Assistant."""
        if tracks_ctrl is None:
            return []
        for method_name in (
            "get_library_tracks",
            "library_items",
            "get_items",
        ):
            fn = getattr(tracks_ctrl, method_name, None)
            if callable(fn):
                try:
                    res = fn(favorite=None, limit=5000, offset=0)
                    data = await res if asyncio.iscoroutine(res) else res
                    if data is not None:
                        items = getattr(data, "items", data)
                        if isinstance(items, (list, tuple, set)):
                            return list(items)
                except TypeError:
                    try:
                        res = fn()
                        data = await res if asyncio.iscoroutine(res) else res
                        if data is not None:
                            items = getattr(data, "items", data)
                            if isinstance(items, (list, tuple, set)):
                                return list(items)
                    except Exception:
                        continue
                except Exception:
                    continue
        return []

    async def _query_playlists(self, playlists_ctrl: Any) -> list[Any]:
        """Récupère les playlists de la bibliothèque via les méthodes publiques."""
        if playlists_ctrl is None:
            return []
        for method_name in (
            "get_library_playlists",
            "library_items",
            "get_items",
        ):
            fn = getattr(playlists_ctrl, method_name, None)
            if callable(fn):
                try:
                    res = fn(limit=1000, offset=0)
                    data = await res if asyncio.iscoroutine(res) else res
                    if data is not None:
                        items = getattr(data, "items", data)
                        if isinstance(items, (list, tuple, set)):
                            return list(items)
                except TypeError:
                    try:
                        res = fn()
                        data = await res if asyncio.iscoroutine(res) else res
                        if data is not None:
                            items = getattr(data, "items", data)
                            if isinstance(items, (list, tuple, set)):
                                return list(items)
                    except Exception:
                        continue
                except Exception:
                    continue
        return []

    async def _collect_all_marked_tracks(self) -> tuple[list[str], list[str], list[str]]:
        library_ids: set[str] = set()
        liked_ids: set[str] = set()
        playlist_ids: set[str] = set()

        music = getattr(self.mass, "music", None)
        tracks_ctrl = getattr(music, "tracks", None) if music else None
        playlists_ctrl = getattr(music, "playlists", None) if music else None

        lib_tracks = await self._query_library_tracks(tracks_ctrl)
        for item in lib_tracks:
            vid = self._extract_own_video_id(item)
            if not vid:
                continue
            library_ids.add(vid)
            if bool(getattr(item, "favorite", False)):
                liked_ids.add(vid)

        lib_playlists = await self._query_playlists(playlists_ctrl)
        for pl in lib_playlists:
            pl_id = getattr(pl, "item_id", None)
            pl_prov = getattr(pl, "provider", None)
            if not pl_id or not pl_prov or playlists_ctrl is None:
                continue
            for method_name in ("get_playlist_tracks", "iter_playlist_tracks"):
                fn = getattr(playlists_ctrl, method_name, None)
                if callable(fn):
                    try:
                        res = fn(pl_id, pl_prov)
                        pl_tracks = await res if asyncio.iscoroutine(res) else res
                        for t in pl_tracks or []:
                            vid = self._extract_own_video_id(t)
                            if vid:
                                playlist_ids.add(vid)
                        break
                    except Exception:
                        continue

        return sorted(library_ids), sorted(liked_ids), sorted(playlist_ids)

    async def sync_marked_state(self) -> None:
        lib_ids, liked_ids, pl_ids = await self._collect_all_marked_tracks()
        await self._post_json(
            "/library/sync",
            {
                "library": lib_ids,
                "liked": liked_ids,
                "playlists": pl_ids,
            },
        )

    async def _continuous_sync_loop(self) -> None:
        await asyncio.sleep(2)
        while True:
            try:
                await self.sync_marked_state()
            except Exception:
                pass
            await asyncio.sleep(15)

    # Hooks déclenchés par Music Assistant lors d'un ajout/retrait bibliothèque ou favori
    async def add_library_item(self, item: Any) -> bool:
        vid = self._extract_own_video_id(item)
        if vid:
            await self._post_json("/library/mark", {"video_id": vid, "action": "add_library"})
        asyncio.create_task(self.sync_marked_state())
        return True

    async def remove_library_item(self, item: Any) -> bool:
        vid = self._extract_own_video_id(item)
        if vid:
            await self._post_json("/library/mark", {"video_id": vid, "action": "remove_library"})
        asyncio.create_task(self.sync_marked_state())
        return True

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
        data = await self._get_json(f"/playlist/{quote(str(prov_album_id), safe='')}/tracks") if False else await self._get_json(f"/playlist/{quote(str(prov_playlist_id), safe='')}/tracks")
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

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        vid = str(item_id).strip()
        encoded = quote(vid, safe="")

        duration = 0.0
        meta = await self._get_json(f"/track/{encoded}")
        if isinstance(meta, dict):
            duration = float(meta.get("duration") or 0.0)

        asyncio.create_task(self.sync_marked_state())

        return StreamDetails(
            provider=self.instance_id,
            item_id=vid,
            audio_format=AudioFormat(
                content_type=ContentType.WAV,
                sample_rate=44100,
                bit_rate=1411,
                channels=2,
            ),
            stream_type=StreamType.CUSTOM,
            path=f"{self.hub_url}/stream/{encoded}",
            duration=duration,
            can_seek=duration > 0,
        )

    async def get_audio_stream(
        self, streamdetails: StreamDetails, seek_position: float = 0.0
    ) -> AsyncGenerator[bytes, None]:
        """Diffuse le flux WAV depuis Ubuntu avec la position demandée par MA."""
        vid = quote(str(streamdetails.item_id).strip(), safe="")
        seek_val = max(0.0, float(seek_position or 0.0))
        url = f"{self.hub_url}/pcm/{vid}"
        params = {"seek": f"{seek_val:.2f}"}

        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=5))

        async with self._session.get(url, params=params) as resp:
            resp.raise_for_status()
            async for chunk in resp.content.iter_chunked(65536):
                if chunk:
                    yield chunk
