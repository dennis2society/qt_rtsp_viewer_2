#include "mediainfo.h"

#include <QList>
#include <QRegularExpression>

#include <algorithm>
#include <cmath>
#include <iterator>

QString VideoFormat::resolutionText() const
{
    return hasResolution() ? QStringLiteral("%1×%2").arg(width).arg(height) : QString();
}

QString VideoFormat::fpsText() const
{
    if (fps <= 0.0)
        return {};
    const double rounded = std::round(fps);
    return std::abs(fps - rounded) < 0.01 ? QString::number(static_cast<int>(rounded)) : QString::number(fps, 'f', 2);
}

namespace
{
/// MSB-first bit reader over an RBSP (emulation prevention already removed).
/// Reads past the end yield zeros and set the overflow flag.
class BitReader
{
public:
    explicit BitReader(const QByteArray &data)
        : m_data(data)
    {
    }

    bool overflow() const
    {
        return m_overflow;
    }

    quint32 bits(int n)
    {
        quint32 v = 0;
        for (int i = 0; i < n; ++i)
            v = (v << 1) | bit();
        return v;
    }

    void skip(int n)
    {
        for (int i = 0; i < n; ++i)
            bit();
    }

    quint32 ue()
    {
        int zeros = 0;
        while (bit() == 0) {
            if (++zeros > 31 || m_overflow) {
                m_overflow = true;
                return 0;
            }
        }
        return ((1u << zeros) - 1) + bits(zeros);
    }

    qint32 se()
    {
        const quint32 v = ue();
        return (v & 1) ? static_cast<qint32>((v + 1) / 2) : -static_cast<qint32>(v / 2);
    }

private:
    quint32 bit()
    {
        const qsizetype byte = m_pos >> 3;
        if (byte >= m_data.size()) {
            m_overflow = true;
            return 0;
        }
        const quint32 b = (static_cast<quint8>(m_data.at(byte)) >> (7 - (m_pos & 7))) & 1u;
        ++m_pos;
        return b;
    }

    QByteArray m_data;
    qsizetype m_pos = 0;
    bool m_overflow = false;
};

QByteArray unescapeRbsp(const QByteArray &nal)
{
    QByteArray out;
    out.reserve(nal.size());
    int zeros = 0;
    for (char c : nal) {
        const auto b = static_cast<quint8>(c);
        if (zeros >= 2 && b == 0x03) {
            zeros = 0;
            continue;
        }
        zeros = (b == 0) ? zeros + 1 : 0;
        out.append(c);
    }
    return out;
}

void skipScalingList(BitReader &r, int size)
{
    int last = 8, next = 8;
    for (int j = 0; j < size; ++j) {
        if (next != 0)
            next = (last + r.se() + 256) % 256;
        last = (next == 0) ? last : next;
    }
}

bool plausible(int w, int h)
{
    return w > 0 && h > 0 && w <= 16384 && h <= 16384;
}
} // namespace

namespace MediaInfo
{
QString normaliseCodec(const QString &name)
{
    const QString n = name.trimmed().toUpper();
    if (n.isEmpty())
        return {};
    if (n == QLatin1String("H264") || n == QLatin1String("AVC") || n == QLatin1String("H.264"))
        return QStringLiteral("H.264");
    if (n == QLatin1String("H265") || n == QLatin1String("HEVC") || n == QLatin1String("H.265"))
        return QStringLiteral("H.265");
    if (n == QLatin1String("JPEG") || n == QLatin1String("MJPEG"))
        return QStringLiteral("MJPEG");
    if (n == QLatin1String("MP4V-ES") || n == QLatin1String("MPEG4"))
        return QStringLiteral("MPEG-4");
    if (n == QLatin1String("PCMU"))
        return QStringLiteral("G.711 µ-law");
    if (n == QLatin1String("PCMA"))
        return QStringLiteral("G.711 A-law");
    if (n == QLatin1String("MPEG4-GENERIC") || n == QLatin1String("AAC"))
        return QStringLiteral("AAC");
    return name.trimmed();
}

bool parseH264Sps(const QByteArray &nal, int &width, int &height)
{
    if (nal.size() < 4 || (static_cast<quint8>(nal.at(0)) & 0x1F) != 7)
        return false;
    BitReader r(unescapeRbsp(nal.mid(1)));

    const quint32 profileIdc = r.bits(8);
    r.skip(16); // constraint flags + level_idc
    r.ue(); // seq_parameter_set_id

    quint32 chromaFormatIdc = 1;
    static const quint32 kHighProfiles[] = {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135};
    if (std::find(std::begin(kHighProfiles), std::end(kHighProfiles), profileIdc) != std::end(kHighProfiles)) {
        chromaFormatIdc = r.ue();
        if (chromaFormatIdc == 3)
            r.skip(1); // separate_colour_plane_flag
        r.ue(); // bit_depth_luma_minus8
        r.ue(); // bit_depth_chroma_minus8
        r.skip(1); // qpprime_y_zero_transform_bypass_flag
        if (r.bits(1)) { // seq_scaling_matrix_present_flag
            const int lists = (chromaFormatIdc != 3) ? 8 : 12;
            for (int i = 0; i < lists; ++i)
                if (r.bits(1))
                    skipScalingList(r, i < 6 ? 16 : 64);
        }
    }

    r.ue(); // log2_max_frame_num_minus4
    const quint32 pocType = r.ue();
    if (pocType == 0) {
        r.ue(); // log2_max_pic_order_cnt_lsb_minus4
    } else if (pocType == 1) {
        r.skip(1); // delta_pic_order_always_zero_flag
        r.se(); // offset_for_non_ref_pic
        r.se(); // offset_for_top_to_bottom_field
        const quint32 n = r.ue();
        for (quint32 i = 0; i < n && !r.overflow(); ++i)
            r.se();
    }
    r.ue(); // max_num_ref_frames
    r.skip(1); // gaps_in_frame_num_value_allowed_flag
    const quint32 widthMbs = r.ue() + 1;
    const quint32 heightMapUnits = r.ue() + 1;
    const quint32 frameMbsOnly = r.bits(1);
    if (!frameMbsOnly)
        r.skip(1); // mb_adaptive_frame_field_flag
    r.skip(1); // direct_8x8_inference_flag

    quint32 cropL = 0, cropR = 0, cropT = 0, cropB = 0;
    if (r.bits(1)) {
        cropL = r.ue();
        cropR = r.ue();
        cropT = r.ue();
        cropB = r.ue();
    }
    if (r.overflow())
        return false;

    const int subW = (chromaFormatIdc == 1 || chromaFormatIdc == 2) ? 2 : 1;
    const int subH = (chromaFormatIdc == 1) ? 2 : 1;
    const int cropUnitX = (chromaFormatIdc == 0) ? 1 : subW;
    const int cropUnitY = ((chromaFormatIdc == 0) ? 1 : subH) * static_cast<int>(2 - frameMbsOnly);

    const int w = static_cast<int>(widthMbs * 16) - cropUnitX * static_cast<int>(cropL + cropR);
    const int h = static_cast<int>((2 - frameMbsOnly) * heightMapUnits * 16) - cropUnitY * static_cast<int>(cropT + cropB);
    if (!plausible(w, h))
        return false;
    width = w;
    height = h;
    return true;
}

bool parseH265Sps(const QByteArray &nal, int &width, int &height)
{
    if (nal.size() < 6 || ((static_cast<quint8>(nal.at(0)) >> 1) & 0x3F) != 33)
        return false;
    BitReader r(unescapeRbsp(nal.mid(2)));

    r.skip(4); // sps_video_parameter_set_id
    const quint32 maxSubLayersMinus1 = r.bits(3);
    r.skip(1); // sps_temporal_id_nesting_flag

    // profile_tier_level(1, maxSubLayersMinus1)
    r.skip(88); // general profile space/tier/idc, compatibility + constraint flags
    r.skip(8); // general_level_idc
    bool profilePresent[8] = {};
    bool levelPresent[8] = {};
    for (quint32 i = 0; i < maxSubLayersMinus1; ++i) {
        profilePresent[i] = r.bits(1);
        levelPresent[i] = r.bits(1);
    }
    if (maxSubLayersMinus1 > 0)
        for (quint32 i = maxSubLayersMinus1; i < 8; ++i)
            r.skip(2);
    for (quint32 i = 0; i < maxSubLayersMinus1; ++i) {
        if (profilePresent[i])
            r.skip(88);
        if (levelPresent[i])
            r.skip(8);
    }

    r.ue(); // sps_seq_parameter_set_id
    const quint32 chromaFormatIdc = r.ue();
    if (chromaFormatIdc == 3)
        r.skip(1); // separate_colour_plane_flag
    int w = static_cast<int>(r.ue());
    int h = static_cast<int>(r.ue());
    if (r.bits(1)) { // conformance_window_flag
        const int subW = (chromaFormatIdc == 1 || chromaFormatIdc == 2) ? 2 : 1;
        const int subH = (chromaFormatIdc == 1) ? 2 : 1;
        const int l = static_cast<int>(r.ue());
        const int rr = static_cast<int>(r.ue());
        const int t = static_cast<int>(r.ue());
        const int b = static_cast<int>(r.ue());
        w -= subW * (l + rr);
        h -= subH * (t + b);
    }
    if (r.overflow() || !plausible(w, h))
        return false;
    width = w;
    height = h;
    return true;
}

SdpInfo parseSdp(const QByteArray &sdp)
{
    SdpInfo info;
    enum class Section {
        Session,
        Video,
        Audio,
        Other
    } section = Section::Session;
    QByteArray videoPt, audioPt;
    QByteArray videoFmtp;
    bool videoDone = false; // only the first video track is described
    bool audioDone = false;

    const QList<QByteArray> lines = sdp.split('\n');
    for (QByteArray line : lines) {
        line = line.trimmed();
        if (line.size() < 2 || line.at(1) != '=')
            continue;
        const char type = line.at(0);
        const QByteArray value = line.mid(2);

        if (type == 'm') {
            const QList<QByteArray> parts = value.split(' ');
            const QByteArray media = parts.value(0);
            if (media == "video" && !info.hasVideo) {
                section = Section::Video;
                info.hasVideo = true;
                videoPt = parts.value(3);
            } else if (media == "audio" && audioPt.isEmpty()) {
                section = Section::Audio;
                audioPt = parts.value(3);
            } else {
                if (section == Section::Video)
                    videoDone = true;
                if (section == Section::Audio)
                    audioDone = true;
                section = Section::Other;
            }
            continue;
        }
        if (type == 's' && section == Section::Session) {
            info.sessionName = QString::fromUtf8(value).trimmed();
            continue;
        }
        if (type == 'b' && section == Section::Video && !videoDone && value.startsWith("AS:")) {
            // Many cameras put nonsense here (e.g. "AS:4"); only trust sane values.
            const int kbps = value.mid(3).toInt();
            if (kbps >= 32)
                info.video.bitrateKbps = kbps;
            continue;
        }
        if (type != 'a')
            continue;

        const int colon = value.indexOf(':');
        const QByteArray attr = colon < 0 ? value : value.left(colon);
        const QByteArray arg = colon < 0 ? QByteArray() : value.mid(colon + 1).trimmed();

        if (section == Section::Audio && !audioDone && attr == "rtpmap") {
            const int sp = arg.indexOf(' ');
            if (sp > 0 && arg.left(sp) == audioPt)
                info.audioCodec = normaliseCodec(QString::fromLatin1(arg.mid(sp + 1).split('/').value(0)));
            continue;
        }
        if (section != Section::Video || videoDone)
            continue;

        if (attr == "rtpmap") {
            const int sp = arg.indexOf(' ');
            if (sp > 0 && arg.left(sp) == videoPt)
                info.video.codec = normaliseCodec(QString::fromLatin1(arg.mid(sp + 1).split('/').value(0)));
        } else if (attr == "fmtp") {
            const int sp = arg.indexOf(' ');
            if (sp > 0 && arg.left(sp) == videoPt)
                videoFmtp = arg.mid(sp + 1);
        } else if (attr == "framerate" || attr == "x-framerate") {
            info.video.fps = arg.toDouble();
        } else if (attr == "x-dimensions") {
            const QList<QByteArray> wh = arg.split(',');
            if (wh.size() == 2) {
                info.video.width = wh.at(0).trimmed().toInt();
                info.video.height = wh.at(1).trimmed().toInt();
            }
        } else if (attr == "cliprect" && !info.video.hasResolution()) {
            // a=cliprect:top,left,bottom,right
            const QList<QByteArray> c = arg.split(',');
            if (c.size() == 4) {
                info.video.width = c.at(3).trimmed().toInt() - c.at(1).trimmed().toInt();
                info.video.height = c.at(2).trimmed().toInt() - c.at(0).trimmed().toInt();
            }
        }
    }

    // Parameter sets: H.264 "sprop-parameter-sets=SPS,PPS"; H.265 "sprop-sps=...".
    if (!videoFmtp.isEmpty()) {
        QByteArray spsB64;
        QByteArray all;
        for (const QByteArray &rawParam : videoFmtp.split(';')) {
            const QByteArray param = rawParam.trimmed();
            const int eq = param.indexOf('=');
            if (eq < 0)
                continue;
            const QByteArray key = param.left(eq).trimmed().toLower();
            const QByteArray val = param.mid(eq + 1).trimmed();
            if (key == "sprop-parameter-sets") {
                spsB64 = val.split(',').value(0);
                all += val;
            } else if (key == "sprop-sps") {
                spsB64 = val;
                all += val;
            } else if (key == "sprop-vps" || key == "sprop-pps") {
                all += val;
            }
        }
        info.parameterSets = all;
        if (!spsB64.isEmpty()) {
            const QByteArray nal = QByteArray::fromBase64(spsB64);
            int w = 0, h = 0;
            const bool ok = (info.video.codec == QLatin1String("H.265")) ? parseH265Sps(nal, w, h) : parseH264Sps(nal, w, h);
            if (ok) {
                info.video.width = w;
                info.video.height = h;
            }
        }
    }
    if (!plausible(info.video.width, info.video.height))
        info.video.width = info.video.height = 0;
    return info;
}
} // namespace MediaInfo
