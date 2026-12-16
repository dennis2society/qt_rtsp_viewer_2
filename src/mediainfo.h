#pragma once

#include <QByteArray>
#include <QString>

/// Stream format details gathered from SDP, SPS, ONVIF or an FFmpeg probe.
/// Zero / empty means "unknown".
struct VideoFormat {
    QString codec; // normalised: "H.264", "H.265", "MJPEG", "MPEG-4", ...
    int width = 0;
    int height = 0;
    double fps = 0.0;
    int bitrateKbps = 0;

    bool hasResolution() const
    {
        return width > 0 && height > 0;
    }
    QString resolutionText() const;
    QString fpsText() const;
};

/// What a DESCRIBE reply's SDP body says about the first video track.
struct SdpInfo {
    bool hasVideo = false;
    VideoFormat video;
    QByteArray parameterSets; // raw sprop-* value, used to recognise identical streams
    QString audioCodec;
    QString sessionName; // s= line
};

namespace MediaInfo
{
/// Map RTP / FFmpeg / ONVIF codec names onto one display spelling.
QString normaliseCodec(const QString &name);

SdpInfo parseSdp(const QByteArray &sdp);

/// Decode width/height from an H.264 or H.265 sequence parameter set
/// (NAL unit including its header, emulation-prevention bytes still present).
bool parseH264Sps(const QByteArray &nal, int &width, int &height);
bool parseH265Sps(const QByteArray &nal, int &width, int &height);
} // namespace MediaInfo
