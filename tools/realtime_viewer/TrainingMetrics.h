#pragma once
#include "WorkspaceUi.h"
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace viewer {
    class TrainingMetrics {
        std::filesystem::path path_;
        std::uintmax_t offset_=0;
        std::filesystem::file_time_type stamp_{};
        std::string partial_;
        std::vector<std::string> header_;
        static constexpr ImVec4 plotColors_[]={ui::blue,ui::accent,ui::green,{.82f,.5f,.76f,1},{.85f,.5f,.47f,1}};
        static std::vector<std::string> fields(const std::string& line) {
            std::vector<std::string> result;std::string value;bool quoted=false;
            for(std::size_t i=0;i<line.size();++i) {
                const char c=line[i];
                if(c=='"') {if(quoted&&i+1<line.size()&&line[i+1]=='"') {value+='"';++i;}else quoted=!quoted;}
                else if(c==','&&!quoted) {result.push_back(value);value.clear();}
                else if(c!='\r')value+=c;
            }
            result.push_back(value);return result;
        }
        static float number(const std::string& value) {
            char* end=nullptr;const float result=std::strtof(value.c_str(),&end);
            return end==value.c_str()||*end!='\0'?std::numeric_limits<float>::quiet_NaN():result;
        }
    public:
        using Series = std::vector<std::pair<const char*,const char*>>;

        static ImVec4 seriesColor(const Series& series, std::size_t index) {
            if (index < series.size()) {
                const std::string_view key = series[index].first;
                if (key == "loss_mls_weighted") return {.96f, .40f, .40f, 1.f};
                if (key == "loss_alpha_weighted_mean") return ui::green;
            }
            return plotColors_[index % std::size(plotColors_)];
        }

        inline static const Series depthNormalSeries{
            {"loss_depth_distortion_weighted_mean", "Depth (left)"},
            {"loss_normal_consistency_weighted_mean", "Normal (right)"}};
        inline static const Series mlsAlphaSeries{
            {"loss_mls_weighted", "MLS (left)"},
            {"loss_alpha_weighted_mean", "Alpha (right)"}};
        inline static const Series slabSeries{{"loss_intra_slab_depth_weighted_mean", "Slab"}};

        [[nodiscard]] const Series& alphaRegularizers() const {
            static const Series alphaOnly{{"loss_alpha_weighted_mean", "Alpha"}};
            return columns.contains("loss_mls_weighted") ? mlsAlphaSeries : alphaOnly;
        }

        [[nodiscard]] double latestRegularizerTotal() const {
            double total = 0.;
            bool recorded = false;
            for (const auto* group : {&depthNormalSeries, &alphaRegularizers(), &slabSeries})
                for (const auto& term : *group) {
                    if (!columns.contains(term.first)) continue;
                    recorded = true;
                    total += latest(term.first);
                }
            return recorded ? total : std::numeric_limits<double>::quiet_NaN();
        }

        static float iterationsPerSecond(float seconds) {
            if (seconds > 0.f && std::isfinite(seconds)) {
                const float rate = 1.f / seconds;
                if (std::isfinite(rate)) return rate;
            }
            return std::numeric_limits<float>::quiet_NaN();
        }

        std::vector<float> iterations;
        std::map<std::string,std::vector<float>> columns;
        std::map<std::string,std::string> latestText;
        void reset() {offset_=0;partial_.clear();header_.clear();iterations.clear();columns.clear();latestText.clear();}
        bool update(const std::filesystem::path& path,bool rewritten=false) {
            std::error_code error;const auto size=std::filesystem::file_size(path,error);if(error)return false;
            const auto stamp=std::filesystem::last_write_time(path,error);
            if(path!=path_||size<offset_||(rewritten&&stamp!=stamp_)) {reset();path_=path;}
            stamp_=stamp;if(size==offset_)return false;
            std::ifstream stream(path,std::ios::binary);if(!stream)return false;
            stream.seekg(static_cast<std::streamoff>(offset_));
            std::string chunk(static_cast<std::size_t>(std::min<std::uintmax_t>(size-offset_,512*1024)),'\0');
            stream.read(chunk.data(),chunk.size());chunk.resize(static_cast<std::size_t>(stream.gcount()));offset_+=chunk.size();partial_+=chunk;
            std::size_t begin=0,end=0;
            while((end=partial_.find('\n',begin))!=std::string::npos) {
                const auto row=fields(partial_.substr(begin,end-begin));begin=end+1;
                if(header_.empty()) {
                    header_=row;
                    // Keep the first occurrence of a named column. Duplicate
                    // headers must not append two values per iteration.
                    std::set<std::string> names;
                    for(auto& name:header_)if(name.empty()||!names.insert(name).second)name.clear();
                    continue;
                }
                if(row.size()!=header_.size())continue;
                auto it=std::find(header_.begin(),header_.end(),"iteration");if(it==header_.end())continue;
                const float step=number(row[it-header_.begin()]);if(!std::isfinite(step))continue;
                const auto coverage=std::find(header_.begin(),header_.end(),"loss_average_is_complete");
                const bool partialLoss=coverage!=header_.end() &&
                    (row[coverage-header_.begin()]=="False" || row[coverage-header_.begin()]=="0");
                iterations.push_back(step);
                for(std::size_t i=0;i<row.size();++i)if(!header_[i].empty()) {
                    const auto& key=header_[i];
                    const bool hide=partialLoss && key.starts_with("loss_") && key.ends_with("_mean");
                    columns[key].push_back(hide ? std::numeric_limits<float>::quiet_NaN() : number(row[i]));
                    latestText[key]=row[i];
                }
                if (columns.contains("iteration_time_sec") && !latestText.contains("iterations_per_second"))
                    columns["iterations_per_second"].push_back(iterationsPerSecond(latest("iteration_time_sec")));
            }
            partial_.erase(0,begin);return true;
        }
        [[nodiscard]] float latest(const std::string& key) const {
            const auto it=columns.find(key);return it==columns.end()||it->second.empty()?std::numeric_limits<float>::quiet_NaN():it->second.back();
        }
        struct IterationRate {
            int count;
            double perSecond;
        };

        // Throughput is updates / elapsed time, including slow checkpoint steps.
        // The fixed window is independent of the visible plot range.
        [[nodiscard]] std::optional<IterationRate> recentIterationRate() const {
            constexpr int window = 1000;
            if (iterations.empty()) return std::nullopt;
            const double end = iterations.back();
            const auto times = columns.find("total_time_sec");
            if (times != columns.end() && times->second.size() == iterations.size()) {
                const auto& elapsed = times->second;
                const double boundary = end - window;
                size_t first = iterations.size() - 1;
                if (std::isfinite(elapsed.back()) && elapsed.back() > 0) {
                    for (size_t i = first; i-- > 0;) {
                        if (iterations[i] > iterations[first]) break;
                        if (iterations[i] == iterations[first] || !std::isfinite(elapsed[i])) continue;
                        if (elapsed[i] < 0 || elapsed[i] > elapsed[first]) break; // clock restarted
                        if (iterations[i] <= boundary) {
                            // Interpolate only when a sparse log skips the boundary.
                            const double f = (boundary - iterations[i]) / (iterations[first] - iterations[i]);
                            const double start = std::lerp(double(elapsed[i]), double(elapsed[first]), f);
                            if (elapsed.back() > start)
                                return IterationRate{window, window / (elapsed.back() - start)};
                            break;
                        }
                        first = i;
                    }
                    int count = int(end - iterations[first]);
                    double seconds = double(elapsed.back()) - elapsed[first];
                    // Include the first observed update even on a resumed run.
                    const double duration = sample("iteration_time_sec", first);
                    if (iterations[first] > 0 && duration > 0 && std::isfinite(duration)) {
                        ++count;
                        seconds += duration;
                    } else if (iterations[first] == 1 && elapsed[first] > 0) {
                        ++count;
                        seconds += elapsed[first];
                    }
                    if (count > 0 && seconds > 0) return IterationRate{count, count / seconds};
                }
            }
            // Older CSVs may have only individual durations. Use the contiguous
            // timed suffix so missing updates never count as zero-time updates.
            int count = 0;
            double seconds = 0;
            for (size_t i = iterations.size(); i-- > 0 && count < window;) {
                if (count && iterations[i] == end - count + 1) continue;
                const double duration = sample("iteration_time_sec", i);
                if (iterations[i] != end - count || !std::isfinite(duration) || duration <= 0) break;
                ++count;
                seconds += duration;
            }
            if (count > 0) return IterationRate{count, count / seconds};
            return std::nullopt;
        }
        [[nodiscard]] double sample(const std::string& key,std::size_t index,bool cumulative=false) const {
            const auto it=columns.find(key);
            if(it==columns.end()||index>=it->second.size())return std::numeric_limits<double>::quiet_NaN();
            if(!cumulative)return it->second[index];
            double total=0;
            for(std::size_t i=0;i<=index;++i)if(std::isfinite(it->second[i])&&it->second[i]>0)total+=it->second[i];
            return total;
        }
        [[nodiscard]] std::optional<std::size_t> nearestIteration(double target,double first,double last) const {
            std::optional<std::size_t> nearest;double distance=std::numeric_limits<double>::infinity();
            for(std::size_t i=0;i<iterations.size();++i) {
                const double step=iterations[i];
                if(!std::isfinite(step)||step<first||step>last)continue;
                const double next=std::abs(step-target);
                if(next<=distance) {distance=next;nearest=i;}
            }
            return nearest;
        }
        // Use measured update numbers even when the two runs evaluate at different intervals.
        // Limit the reference to the observed run so a long control does not compress early training.
        [[nodiscard]] TrainingMetrics withControlCD(const TrainingMetrics& control) const {
            TrainingMetrics joined;
            std::map<float,std::array<float,4>> rows;
            const float missing=std::numeric_limits<float>::quiet_NaN();
            const std::array<float,4> empty{missing,missing,missing,missing};
            const float end=iterations.empty()?std::numeric_limits<float>::infinity():
                *std::max_element(iterations.begin(),iterations.end());
            const std::array<const char*,4> keys{"cd","accuracy","completion","control_cd"};
            for(std::size_t i=0;i<iterations.size();++i) {
                auto& row=rows.try_emplace(iterations[i],empty).first->second;
                for(std::size_t c=0;c<3;++c)row[c]=static_cast<float>(sample(keys[c],i));
            }
            for(std::size_t i=0;i<control.iterations.size();++i) {
                const float step=control.iterations[i];
                const float cd=static_cast<float>(control.sample("cd",i));
                if(step<=end&&std::isfinite(cd))rows.try_emplace(step,empty).first->second[3]=cd;
            }
            for(const auto& [step,row]:rows) {
                joined.iterations.push_back(step);
                for(std::size_t c=0;c<keys.size();++c)joined.columns[keys[c]].push_back(row[c]);
            }
            return joined;
        }
        void drawRecentRate(const std::optional<IterationRate>& rate, const char* plotTitle=nullptr) const {
            if (!rate) {
                if (plotTitle) ImGui::TextUnformatted(plotTitle);
                return;
            }
            char label[80];
            std::snprintf(label, sizeof(label), "Avg %.2f%s (last %d)",
                          rate->perSecond, plotTitle ? "" : " it/s", rate->count);
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            if (plotTitle) {
                const float width = ImGui::GetContentRegionAvail().x - gap;
                if (ImGui::CalcTextSize(plotTitle).x + ImGui::CalcTextSize(label).x > width) {
                    std::snprintf(label, sizeof(label), "Avg %.2f", rate->perSecond);
                    const float titleWidth = width - ImGui::CalcTextSize(label).x;
                    if (ImGui::CalcTextSize(plotTitle).x > titleWidth)
                        plotTitle = ImGui::CalcTextSize("Rate (it/s)").x <= titleWidth ? "Rate (it/s)" : "it/s";
                }
                ImGui::TextUnformatted(plotTitle);
            }
            const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            const float available = right - ImGui::GetItemRectMax().x - gap;
            if (ImGui::CalcTextSize(label).x <= available) ImGui::SameLine();
            ImGui::TextColored(ui::blue, "%s", label);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Updates per elapsed second over the last %d iterations, ending at %.0f.",
                                  rate->count, iterations.back());
        }
        void plotIterationRate(const std::optional<IterationRate>& rate, bool rolling, int window) const {
            constexpr const char* title = "Iteration rate (it/s)";
            static const Series series{{"iterations_per_second", "Latest"}};
            drawRecentRate(rate, title);
            drawPlotLegend(series);
            drawPlotArea(title, series, rolling, window);
        }
        void drawPlotHeading(const char* label,const Series& series,bool integerCounts=false,bool cumulative=false) const {
            ImGui::TextUnformatted(label);
            drawPlotLegend(series,integerCounts,cumulative);
        }
        void drawPlotLegend(const Series& series,bool integerCounts=false,bool cumulative=false) const {
            const float legendRight=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
            for(std::size_t i=0;i<series.size();++i) {
                char text[160];double value=cumulative&&!iterations.empty()?
                    sample(series[i].first,iterations.size()-1,true):latest(series[i].first);
                // Union-aligned control checkpoints may end before the current run's latest measurement.
                if(!std::isfinite(value)&&std::string_view(series[i].first)=="control_cd") {
                    if(const auto col=columns.find("control_cd");col!=columns.end())
                        for(auto it=col->second.rbegin();it!=col->second.rend();++it)
                            if(std::isfinite(*it)) {value=*it;break;}
                }
                if(!std::isfinite(value))std::snprintf(text,sizeof(text),"%s —",series[i].second);
                else std::snprintf(text,sizeof(text),integerCounts?"%s %.0f":"%s %.4g",series[i].second,value);
                if(i&&ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+ImGui::CalcTextSize(text).x<legendRight)ImGui::SameLine();
                ImGui::TextColored(seriesColor(series,i),"%s",text);
            }
        }
        void plot(const char* label,const Series& series,bool rolling,int window,bool logarithmic=false,float height=120,
                  bool independentRightAxis=false,bool integerCounts=false,bool cumulative=false) const {
            drawPlotHeading(label,series,integerCounts,cumulative);
            drawPlotArea(label,series,rolling,window,logarithmic,height,independentRightAxis,integerCounts,cumulative);
        }
        void drawPlotArea(const char* label,const Series& series,bool rolling,int window,bool logarithmic=false,float height=120,
                          bool independentRightAxis=false,bool integerCounts=false,bool cumulative=false) const {
            ImGui::PushID(label);
            const auto color = [&](std::size_t i) { return ImGui::GetColorU32(seriesColor(series,i)); };
            const auto origin=ImGui::GetCursorScreenPos();const ImVec2 size(std::max(60.f,ImGui::GetContentRegionAvail().x),height);
            ImGui::InvisibleButton("##plot",size);const bool hovered=ImGui::IsItemHovered();auto* draw=ImGui::GetWindowDrawList();
            draw->AddRectFilled(origin,ImVec2(origin.x+size.x,origin.y+size.y),ImGui::GetColorU32(ui::canvas),4);
            if(iterations.empty()) {draw->AddText(ImVec2(origin.x+8,origin.y+8),ImGui::GetColorU32(ui::muted),"Waiting for metrics.csv");ImGui::PopID();return;}
            double first=std::numeric_limits<double>::infinity(),last=-first;
            for(float step:iterations)if(std::isfinite(step)) {first=std::min(first,static_cast<double>(step));last=std::max(last,static_cast<double>(step));}
            if(!std::isfinite(first)) {ImGui::PopID();return;}
            if(rolling)first=std::max(first,last-std::max(1,window));
            // Adding one is ineffective at large iteration magnitudes, even in
            // double precision. Reserve a representable nonzero plotting span.
            if(last<=first)last=first+std::max(1.,std::abs(first)*1e-6);
            std::array<double,2> low{std::numeric_limits<double>::infinity(),std::numeric_limits<double>::infinity()},high{-low[0],-low[1]};
            const auto scale=[&](double value) {return logarithmic?(value>0?std::log10(value):std::numeric_limits<double>::quiet_NaN()):value;};
            // In a dual-axis plot, the first series uses the left axis and the rest share the right axis.
            const auto axisForSeries=[independentRightAxis](std::size_t index) {return independentRightAxis&&index>0?1:0;};
            for(std::size_t c=0;c<series.size();++c)if(const auto it=columns.find(series[c].first);it!=columns.end()) {
                const int axis=axisForSeries(c);
                const auto count=std::min(iterations.size(),it->second.size());
                double total=0;
                for(std::size_t i=0;i<count;++i) {
                    const double raw=it->second[i];
                    if(cumulative&&std::isfinite(raw)&&raw>0)total+=raw;
                    if(!std::isfinite(iterations[i])||iterations[i]<first)continue;
                    const double y=scale(cumulative?total:raw);if(std::isfinite(y)) {low[axis]=std::min(low[axis],y);high[axis]=std::max(high[axis],y);}
                }
            }
            if(!std::isfinite(low[0])&&(!independentRightAxis||!std::isfinite(low[1]))) {ImGui::PopID();return;}
            for(int axis=0;axis<(independentRightAxis?2:1);++axis) {
                if(!std::isfinite(low[axis])) continue;
                if(high[axis]<=low[axis])high[axis]=low[axis]+std::max(std::numeric_limits<double>::min(),low[axis]==0?1.:std::abs(low[axis])*.1);
            }
            const float margin=independentRightAxis?std::min(48.f,size.x*.22f):5.f;
            const float left=origin.x+margin,right=origin.x+size.x-margin,top=origin.y+7,bottom=origin.y+size.y-19;
            for(int i=1;i<4;++i) {const float y=top+(bottom-top)*i/4;draw->AddLine(ImVec2(left,y),ImVec2(right,y),ImGui::GetColorU32(ui::border));}
            if(independentRightAxis) {
                draw->AddLine(ImVec2(left,top),ImVec2(left,bottom),color(0));
                draw->AddLine(ImVec2(right,top),ImVec2(right,bottom),color(1));
                for(int tick=0;tick<=2;++tick) {
                    const float fraction=tick*.5f,y=bottom-(bottom-top)*fraction;
                    for(int axis=0;axis<2;++axis) {
                        if (!std::isfinite(low[axis])) continue;
                        const double scaled=low[axis]+(high[axis]-low[axis])*fraction;
                        const double value=logarithmic?std::pow(10.,scaled):scaled;
                        char text[48];std::snprintf(text,sizeof(text),"%.2g",value);
                        const auto extent=ImGui::CalcTextSize(text);
                        const float x=axis==0?left-extent.x-4:right+4;
                        draw->AddText(ImVec2(x,y-extent.y*.5f),color(axis),text);
                    }
                }
            }
            // Draw a min/max envelope per pixel column. Full history stays in
            // memory and brief spikes remain visible without millions of vertices.
            const int buckets=static_cast<int>(std::clamp(static_cast<double>(right-left),1.,16384.));
            for(std::size_t c=0;c<series.size();++c)if(const auto it=columns.find(series[c].first);it!=columns.end()) {
                const int axis=axisForSeries(c);
                std::vector<double> minimum(buckets,std::numeric_limits<double>::infinity()),maximum(buckets,-std::numeric_limits<double>::infinity());
                const auto count=std::min(iterations.size(),it->second.size());
                double total=0;
                for(std::size_t i=0;i<count;++i) {
                    const double raw=it->second[i];
                    if(cumulative&&std::isfinite(raw)&&raw>0)total+=raw;
                    if(!std::isfinite(iterations[i])||iterations[i]<first)continue;
                    const double y=scale(cumulative?total:raw);if(!std::isfinite(y))continue;
                    const double fraction=std::clamp((static_cast<double>(iterations[i])-first)/(last-first),0.,1.);
                    const int x=static_cast<int>(fraction*(buckets-1));
                    minimum[x]=std::min(minimum[x],y);maximum[x]=std::max(maximum[x],y);
                }
                const auto traceColor = color(c);
                std::optional<ImVec2> previous;
                for(int x=0;x<buckets;++x)if(std::isfinite(minimum[x])) {
                    const auto point=[&](double y) {
                        const double fraction=std::clamp((y-low[axis])/(high[axis]-low[axis]),0.,1.);
                        return ImVec2(left+x,static_cast<float>(bottom-fraction*(bottom-top)));
                    };
                    const auto a=point(minimum[x]),b=point(maximum[x]);
                    draw->AddLine(a,b,traceColor,1.3f);
                    if(previous)draw->AddLine(*previous,a,traceColor,1.3f);else draw->AddCircleFilled(a,2,traceColor);
                    previous=b;
                }
            }
            char range[160];
            if(independentRightAxis)std::snprintf(range,sizeof(range),"Iteration %.0f — %.0f%s",first,last,logarithmic?"  ·  Log vertical scale":"");
            else std::snprintf(range,sizeof(range),integerCounts?"Iteration %.0f — %.0f    %sY %.0f … %.0f":"Iteration %.0f — %.0f    %sY %.4g … %.4g",first,last,logarithmic?"log10 ":"",low[0],high[0]);
            draw->AddText(ImVec2(left,bottom+3),ImGui::GetColorU32(ui::muted),range);
            if(hovered) {
                const double fraction=std::clamp(static_cast<double>((ImGui::GetIO().MousePos.x-left)/(right-left)),0.,1.);
                if(const auto index=nearestIteration(first+fraction*(last-first),first,last)) {
                    const float x=left+static_cast<float>((iterations[*index]-first)/(last-first))*(right-left);
                    draw->AddLine(ImVec2(x,top),ImVec2(x,bottom),ImGui::GetColorU32(ui::muted));
                    ImGui::BeginTooltip();ImGui::TextUnformatted(label);
                    ImGui::Text("Iteration %.0f",iterations[*index]);
                    if(cumulative)ImGui::TextDisabled("Accumulated from the start of the run");
                    ImGui::Separator();
                    for(std::size_t c=0;c<series.size();++c) {
                        const double value=sample(series[c].first,*index,cumulative);
                        if(std::isfinite(value)) {
                            ImGui::TextColored(seriesColor(series,c),integerCounts?"%s: %.0f":"%s: %.9g",series[c].second,value);
                            const int axis=axisForSeries(c);
                            const double y=scale(value);
                            if(std::isfinite(y))draw->AddCircleFilled(ImVec2(x,bottom-static_cast<float>(std::clamp(
                                (y-low[axis])/(high[axis]-low[axis]),0.,1.))*(bottom-top)),3.5f,color(c));
                        } else ImGui::TextDisabled("%s: not recorded",series[c].second);
                    }
                    ImGui::EndTooltip();
                }
            }
            ImGui::PopID();
        }
    };
}
