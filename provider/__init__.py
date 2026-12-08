from __future__ import annotations

import asyncio
import subprocess
from typing import TYPE_CHECKING

import yt_dlp
from music_assistant_models.enums import (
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
from ytmusicapi import YTMusic

from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ConfigEntry, ConfigValueType, ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant

SUPPORTED_FEATURES = {
    ProviderFeature.SEARCH,
    ProviderFeature.ARTIST_ALBUMS,
    ProviderFeature.ARTIST_TOPTRACKS,
}


async def setup(
    mass: MusicAssistant,
    manifest: ProviderManifest,
    config: ProviderConfig,
) -> YTMusicStreamProvider:
    """Initialise le fournisseur."""
    return YTMusicStreamProvider(mass, manifest, config, SUPPORTED_FEATURES)


class YTMusicStreamProvider(MusicProvider):
    """Fournisseur musical en streaming à la demande basé sur YouTube Music."""

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
        supported_features: set[ProviderFeature],
    ) -> None:
        super().__init__(mass, manifest, config, supported_features)
        self._yt: YTMusic | None = None
        self._name_to_browse_id: dict[str, str] = {}
        self._browse_id_to_name: dict[str, str] = {}

    async def handle_async_init(self) -> None:
        """Initialise YTMusic dans un thread séparé."""
        self._yt = await asyncio.to_thread(YTMusic)

    @property
    def yt(self) -> YTMusic:
        if self._yt is None:
            self._yt = YTMusic()
        return self._yt

    async def get_config_entries(
        self,
        action: str | None = None,
        values: dict[str, ConfigValueType] | None = None,
    ) -> tuple[ConfigEntry, ...]:
        """Aucune configuration requise."""
        return ()

    def _remember_artist(self, name: str | None, browse_id: str | None) -> None:
        clean_name = (name or "").strip()
        clean_id = (browse_id or "").strip()
        if clean_name and clean_id:
            self._name_to_browse_id[clean_name.lower()] = clean_id
            self._browse_id_to_name[clean_id] = clean_name

    def _is_browse_id(self, value: str) -> bool:
        return bool(value) and (
            value.startswith("UC") or value.startswith("FEmusic_")
        )

    def _resolve_artist_identity(self, raw_id_or_name: str) -> tuple[str, str | None]:
        """Retourne (nom_artiste_canonique, browse_id_optionnel)."""
        val = (raw_id_or_name or "").strip()
        if not val:
            return "Artiste inconnu", None

        if self._is_browse_id(val):
            known_name = self._browse_id_to_name.get(val)
            return known_name or val, val

        cached_id = self._name_to_browse_id.get(val.lower())
        return val, cached_id

    async def _ensure_browse_id(self, artist_name: str) -> str | None:
        """Trouve le browseId YouTube Music correspondant à un nom d'artiste."""
        _, browse_id = self._resolve_artist_identity(artist_name)
        if browse_id:
            return browse_id

        try:
            results = await asyncio.to_thread(
                self.yt.search, artist_name, filter="artists", limit=5
            )
        except Exception:
            return None

        for item in results or []:
            bid = (item.get("browseId") or "").strip()
            found_name = (item.get("artist") or item.get("title") or "").strip()
            if bid and found_name:
                self._remember_artist(found_name, bid)
                if found_name.lower() == artist_name.lower():
                    return bid

        for item in results or []:
            bid = (item.get("browseId") or "").strip()
            found_name = (item.get("artist") or item.get("title") or "").strip()
            if bid:
                self._remember_artist(found_name or artist_name, bid)
                return bid

        return None

    def _mapping(self, item_id: str, url: str | None = None) -> set[ProviderMapping]:
        return {
            ProviderMapping(
                item_id=str(item_id),
                provider_domain=self.domain,
                provider_instance=self.instance_id,
                url=url,
            )
        }

    def _images(self, item: dict) -> list[MediaItemImage]:
        thumbs = item.get("thumbnails")
        if thumbs and isinstance(thumbs, list):
            for thumb in reversed(thumbs):
                if isinstance(thumb, dict) and thumb.get("url"):
                    return [
                        MediaItemImage(
                            type=ImageType.THUMB,
                            path=thumb["url"],
                            provider=self.instance_id,
                            remotely_accessible=True,
                        )
                    ]
        return []

    def _clean_title_artist(self, title: str, artist: str) -> tuple[str, str]:
        if (not artist or artist.lower() in {"inconnu", "unknown"}) and " - " in title:
            left, right = title.split(" - ", 1)
            return right.strip(), left.strip()
        return (title or "Titre inconnu").strip(), (artist or "Artiste inconnu").strip()

    def _parse_duration_float(self, raw_duration: object) -> float:
        """Convertit une durée en float (secondes), avec 0.0 en repli (jamais None)."""
        if raw_duration is None:
            return 0.0
        if isinstance(raw_duration, (int, float)):
            val = float(raw_duration)
            return val if val > 0 else 0.0
        if isinstance(raw_duration, str):
            s = raw_duration.strip()
            if not s:
                return 0.0
            try:
                val = float(s)
                return val if val > 0 else 0.0
            except ValueError:
                pass
            parts = [p.strip() for p in s.split(":") if p.strip().isdigit()]
            if not parts:
                return 0.0
            total = 0.0
            for part in parts:
                total = total * 60.0 + float(part)
            return total if total > 0 else 0.0
        return 0.0

    def _build_artist_item(
        self,
        artist_name: str,
        browse_id: str | None = None,
        images: list[MediaItemImage] | None = None,
    ) -> Artist:
        clean_name = (artist_name or "Artiste inconnu").strip()
        if browse_id:
            self._remember_artist(clean_name, browse_id)
        art = Artist(
            item_id=clean_name,
            provider=self.instance_id,
            name=clean_name,
            provider_mappings=self._mapping(clean_name),
        )
        if images:
            art.metadata.images = images
        return art

    def _parse_track(self, raw: dict, fallback_artist: str = "Artiste inconnu") -> Track | None:
        video_id = raw.get("videoId")
        if not video_id:
            return None
        artists_raw = raw.get("artists") or []
        first_artist = artists_raw[0] if artists_raw and isinstance(artists_raw[0], dict) else {}
        raw_artist = first_artist.get("name") or fallback_artist
        title, artist_name = self._clean_title_artist(raw.get("title", ""), raw_artist)
        browse_id = first_artist.get("browseId")
        self._remember_artist(artist_name, browse_id)

        duration = self._parse_duration_float(
            raw.get("duration_seconds") or raw.get("length") or raw.get("duration")
        )

        track = Track(
            item_id=str(video_id),
            provider=self.instance_id,
            name=title,
            duration=duration,
            provider_mappings=self._mapping(
                video_id, url=f"https://music.youtube.com/watch?v={video_id}"
            ),
        )
        track.artists = [
            self._build_artist_item(
                artist_name=artist_name,
                browse_id=browse_id,
                images=self._images(raw),
            )
        ]
        imgs = self._images(raw)
        if imgs:
            track.metadata.images = imgs
        return track

    async def search(
        self,
        search_query: str,
        media_types: list[MediaType] | None = None,
        limit: int = 25,
    ) -> SearchResults:
        """Recherche artistes, albums, titres et playlists."""
        types = set(
            media_types
            or [MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK, MediaType.PLAYLIST]
        )
        artists: list[Artist] = []
        albums: list[Album] = []
        tracks: list[Track] = []
        playlists: list[Playlist] = []

        if MediaType.ARTIST in types:
            raw_artists = await asyncio.to_thread(
                self.yt.search, search_query, filter="artists", limit=min(limit, 15)
            )
            seen_names: set[str] = set()
            for item in raw_artists or []:
                bid = item.get("browseId")
                name = (item.get("artist") or item.get("title") or "").strip()
                if name and name.lower() not in seen_names:
                    seen_names.add(name.lower())
                    art = self._build_artist_item(
                        artist_name=name,
                        browse_id=bid,
                        images=self._images(item),
                    )
                    artists.append(art)

        if MediaType.TRACK in types:
            raw_songs = await asyncio.to_thread(
                self.yt.search, search_query, filter="songs", limit=limit
            )
            for item in raw_songs or []:
                parsed = self._parse_track(item)
                if parsed:
                    tracks.append(parsed)

        if MediaType.ALBUM in types:
            raw_albums = await asyncio.to_thread(
                self.yt.search, search_query, filter="albums", limit=min(limit, 25)
            )
            for item in raw_albums or []:
                bid = item.get("browseId")
                title = item.get("title")
                if bid and title:
                    alb = Album(
                        item_id=str(bid),
                        provider=self.instance_id,
                        name=title,
                        provider_mappings=self._mapping(bid),
                    )
                    alb_artists = item.get("artists") or []
                    if alb_artists and isinstance(alb_artists[0], dict):
                        a_name = (alb_artists[0].get("name") or "").strip()
                        a_bid = alb_artists[0].get("browseId")
                        if a_name:
                            alb.artists = [self._build_artist_item(a_name, a_bid)]
                    imgs = self._images(item)
                    if imgs:
                        alb.metadata.images = imgs
                    albums.append(alb)

        if MediaType.PLAYLIST in types:
            raw_pl = await asyncio.to_thread(
                self.yt.search, search_query, filter="playlists", limit=min(limit, 20)
            )
            for item in raw_pl or []:
                bid = item.get("browseId")
                title = item.get("title")
                if bid and title:
                    pl = Playlist(
                        item_id=str(bid),
                        provider=self.instance_id,
                        name=title,
                        provider_mappings=self._mapping(bid),
                    )
                    imgs = self._images(item)
                    if imgs:
                        pl.metadata.images = imgs
                    playlists.append(pl)

        return SearchResults(artists=artists, albums=albums, tracks=tracks, playlists=playlists)

    async def get_artist(self, prov_artist_id: str) -> Artist:
        canonical_name, browse_id = self._resolve_artist_identity(prov_artist_id)
        if not browse_id:
            browse_id = await self._ensure_browse_id(canonical_name)

        images: list[MediaItemImage] = []
        resolved_name = canonical_name
        if browse_id:
            try:
                raw = await asyncio.to_thread(self.yt.get_artist, browse_id)
                resolved_name = (raw.get("name") or canonical_name).strip()
                images = self._images(raw)
            except Exception:
                pass

        return self._build_artist_item(
            artist_name=resolved_name,
            browse_id=browse_id,
            images=images,
        )

    async def get_artist_albums(self, prov_artist_id: str) -> list[Album]:
        canonical_name, browse_id = self._resolve_artist_identity(prov_artist_id)
        if not browse_id:
            browse_id = await self._ensure_browse_id(canonical_name)
        if not browse_id:
            return []

        try:
            raw = await asyncio.to_thread(self.yt.get_artist, browse_id)
        except Exception:
            return []

        artist_name = (raw.get("name") or canonical_name).strip()
        albums: list[Album] = []
        for item in (raw.get("albums") or {}).get("results", []):
            bid = item.get("browseId")
            title = item.get("title")
            if bid and title:
                alb = Album(
                    item_id=str(bid),
                    provider=self.instance_id,
                    name=title,
                    provider_mappings=self._mapping(bid),
                )
                alb.artists = [self._build_artist_item(artist_name, browse_id)]
                imgs = self._images(item)
                if imgs:
                    alb.metadata.images = imgs
                albums.append(alb)
        return albums

    async def get_artist_toptracks(self, prov_artist_id: str) -> list[Track]:
        canonical_name, browse_id = self._resolve_artist_identity(prov_artist_id)
        if not browse_id:
            browse_id = await self._ensure_browse_id(canonical_name)
        if not browse_id:
            return []

        try:
            raw = await asyncio.to_thread(self.yt.get_artist, browse_id)
        except Exception:
            return []

        artist_name = (raw.get("name") or canonical_name).strip()
        tracks: list[Track] = []
        for item in (raw.get("songs") or {}).get("results", []):
            parsed = self._parse_track(item, fallback_artist=artist_name)
            if parsed:
                tracks.append(parsed)
        return tracks

    async def get_album(self, prov_album_id: str) -> Album:
        raw = await asyncio.to_thread(self.yt.get_album, prov_album_id)
        album_artist = ((raw.get("artists") or [{}])[0]).get("name") or "Artiste inconnu"
        album_artist_id = ((raw.get("artists") or [{}])[0]).get("browseId")
        alb = Album(
            item_id=str(prov_album_id),
            provider=self.instance_id,
            name=raw.get("title", "Album"),
            provider_mappings=self._mapping(prov_album_id),
        )
        alb.artists = [self._build_artist_item(album_artist, album_artist_id)]
        imgs = self._images(raw)
        if imgs:
            alb.metadata.images = imgs
        return alb

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        raw = await asyncio.to_thread(self.yt.get_album, prov_album_id)
        album_artist = ((raw.get("artists") or [{}])[0]).get("name") or "Artiste inconnu"
        tracks: list[Track] = []
        for item in raw.get("tracks") or []:
            parsed = self._parse_track(item, fallback_artist=album_artist)
            if parsed:
                if not parsed.metadata.images:
                    imgs = self._images(raw)
                    if imgs:
                        parsed.metadata.images = imgs
                tracks.append(parsed)
        return tracks

    async def get_playlist(self, prov_playlist_id: str) -> Playlist:
        raw = await asyncio.to_thread(self.yt.get_playlist, prov_playlist_id, limit=100)
        pl = Playlist(
            item_id=str(prov_playlist_id),
            provider=self.instance_id,
            name=raw.get("title", "Playlist"),
            provider_mappings=self._mapping(prov_playlist_id),
        )
        imgs = self._images(raw)
        if imgs:
            pl.metadata.images = imgs
        return pl

    async def get_playlist_tracks(self, prov_playlist_id: str) -> list[Track]:
        raw = await asyncio.to_thread(self.yt.get_playlist, prov_playlist_id, limit=100)
        tracks: list[Track] = []
        for item in raw.get("tracks") or []:
            parsed = self._parse_track(item)
            if parsed:
                tracks.append(parsed)
        return tracks

    async def get_track(self, prov_track_id: str) -> Track:
        """Récupère les détails d'un morceau à partir de son ID vidéo."""
        try:
            details = await asyncio.to_thread(self.yt.get_song, prov_track_id)
            video_details = details.get("videoDetails") or {}
            title = video_details.get("title") or f"Titre {prov_track_id}"
            artist = video_details.get("author") or "Artiste inconnu"
            title, artist = self._clean_title_artist(title, artist)
            channel_id = video_details.get("channelId")
            duration = self._parse_duration_float(
                video_details.get("lengthSeconds") or video_details.get("duration")
            )

            thumbs = (video_details.get("thumbnail") or {}).get("thumbnails") or []
            images: list[MediaItemImage] = []
            for thumb in reversed(thumbs):
                if isinstance(thumb, dict) and thumb.get("url"):
                    images.append(
                        MediaItemImage(
                            type=ImageType.THUMB,
                            path=thumb["url"],
                            provider=self.instance_id,
                            remotely_accessible=True,
                        )
                    )
                    break

            track = Track(
                item_id=str(prov_track_id),
                provider=self.instance_id,
                name=title,
                duration=duration,
                provider_mappings=self._mapping(
                    prov_track_id,
                    url=f"https://music.youtube.com/watch?v={prov_track_id}",
                ),
            )
            track.artists = [self._build_artist_item(artist, channel_id)]
            if images:
                track.metadata.images = images
            return track
        except Exception as err:
            raise RuntimeError(f"Échec get_track({prov_track_id}): {err}") from err

    def _extract_stream_url_sync(self, video_id: str) -> tuple[str, int, str, float]:
        ydl_opts = {
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "nocheckcertificate": True,
        }
        url = f"https://www.youtube.com/watch?v={video_id}"
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise RuntimeError("Aucune métadonnée retournée par yt-dlp")
                stream_url = info.get("url")
                if not stream_url and info.get("requested_formats"):
                    stream_url = info["requested_formats"][0].get("url")
                if not stream_url:
                    raise RuntimeError("Aucune URL audio trouvée dans la réponse yt-dlp")
                abr = int(info.get("abr") or 128)
                ext = (info.get("ext") or "m4a").lower()
                duration = self._parse_duration_float(info.get("duration"))
                return stream_url, abr, ext, duration
        except Exception as err:
            msg = str(err).strip() or err.__class__.__name__
            raise RuntimeError(f"Extraction audio impossible pour {video_id}: {msg}") from err

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Prépare les détails du flux audio."""
        stream_url, abr, ext, duration = await asyncio.to_thread(
            self._extract_stream_url_sync, item_id
        )
        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=AudioFormat(
                content_type=ContentType.WAV,
                sample_rate=44100,
                bit_rate=1411,
                channels=2,
            ),
            stream_type=StreamType.CUSTOM,
            path=stream_url,
            duration=duration,
            can_seek=False,
            data={"url": stream_url, "ext": ext, "source_abr": abr},
        )

    async def get_audio_stream(
        self,
        streamdetails: StreamDetails,
        seek_position: int = 0,
    ):
        """Génère le flux WAV via ffmpeg avec reconnexion HTTP et secours si -ss renvoie 0 octet."""
        seek_sec = max(0, int(seek_position or 0))
        source_url = (streamdetails.data or {}).get("url") or streamdetails.path
        if not source_url or seek_sec > 0:
            source_url, _, _, _ = await asyncio.to_thread(
                self._extract_stream_url_sync, str(streamdetails.item_id)
            )

        def _build_cmd(url: str, offset: int) -> list[str]:
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "2",
            ]
            if offset > 0:
                cmd.extend(["-ss", str(offset)])
            cmd.extend([
                "-i",
                url,
                "-vn",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-f",
                "wav",
                "pipe:1",
            ])
            return cmd

        def _start_proc(cmd: list[str]) -> subprocess.Popen[bytes]:
            return subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )

        def _read_chunk(proc: subprocess.Popen[bytes], size: int = 65536) -> bytes:
            if proc.stdout is None:
                return b""
            return proc.stdout.read(size)

        def _close_proc(proc: subprocess.Popen[bytes]) -> None:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        proc = await asyncio.to_thread(_start_proc, _build_cmd(source_url, seek_sec))
        first_chunk = await asyncio.to_thread(_read_chunk, proc, 65536)

        if not first_chunk and seek_sec > 0:
            await asyncio.to_thread(_close_proc, proc)
            proc = await asyncio.to_thread(_start_proc, _build_cmd(source_url, 0))
            first_chunk = await asyncio.to_thread(_read_chunk, proc, 65536)

        try:
            if first_chunk:
                yield first_chunk
            while True:
                chunk = await asyncio.to_thread(_read_chunk, proc, 65536)
                if not chunk:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(_close_proc, proc)
