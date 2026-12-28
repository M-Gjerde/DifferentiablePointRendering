#pragma once
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

namespace viewer {
    // Run the system GTK picker without blocking the viewer's event loop.
    class NativeFileDialog {
        pid_t pid_=-1;
        int output_=-1;
        std::string selection_;

        void closeOutput() {
            if(output_>=0) {::close(output_);output_=-1;}
        }
        void stop() {
            if(pid_>0) {
                ::kill(pid_,SIGKILL);
                while(::waitpid(pid_,nullptr,0)<0&&errno==EINTR) {}
                pid_=-1;
            }
            closeOutput();
        }
    public:
        NativeFileDialog()=default;
        NativeFileDialog(const NativeFileDialog&)=delete;
        NativeFileDialog& operator=(const NativeFileDialog&)=delete;
        ~NativeFileDialog() {stop();}
        [[nodiscard]] bool active() const {return pid_>0;}

        void cancel() { stop(); }

        // Zenity uses a separate selection mode for directories.
        void open(std::filesystem::path folder, const std::string& title, const std::string& fileFilter = {}) {
            launch(folder, title, fileFilter, {});
        }
        void save(const std::filesystem::path& suggested, const std::string& title, const std::string& fileFilter) {
            if (suggested.filename().empty()) throw std::invalid_argument("Expected a suggested filename");
            launch(suggested.parent_path(), title, fileFilter, suggested.filename());
        }
    private:
        void launch(std::filesystem::path folder, const std::string& title, const std::string& fileFilter,
                    const std::filesystem::path& filename) {
            if(active())return;
            std::error_code error;
            while(!folder.empty()&&!std::filesystem::is_directory(folder,error)&&folder!=folder.parent_path())
                folder=folder.parent_path();
            if(folder.empty())folder=std::filesystem::current_path();
            std::vector<std::string> arguments{
                "zenity", "--file-selection", "--title=" + title, "--filename=" + (folder / filename).string()};
            if (!filename.empty()) {
                arguments.emplace_back("--save");
                arguments.emplace_back("--confirm-overwrite");
            } else if (fileFilter.empty()) arguments.emplace_back("--directory");
            if (!fileFilter.empty()) {
                arguments.push_back("--file-filter=" + fileFilter);
                arguments.emplace_back("--file-filter=All files | *");
            }
            std::vector<char*> argv;
            for (auto& argument : arguments) argv.push_back(argument.data());
            argv.push_back(nullptr);
            int pipe[2];
            if(::pipe2(pipe,O_CLOEXEC)<0)throw std::runtime_error("Could not open system picker: "+std::string(std::strerror(errno)));
            if(::fcntl(pipe[0],F_SETFL,O_NONBLOCK)<0) {
                const auto reason=std::string(std::strerror(errno));
                ::close(pipe[0]);::close(pipe[1]);
                throw std::runtime_error("Could not open system picker: "+reason);
            }
            posix_spawn_file_actions_t actions;
            int result=::posix_spawn_file_actions_init(&actions);
            if(!result) {
                result=::posix_spawn_file_actions_addclose(&actions,pipe[0]);
                if(!result)result=::posix_spawn_file_actions_adddup2(&actions,pipe[1],STDOUT_FILENO);
                if(!result)result=::posix_spawn_file_actions_addclose(&actions,pipe[1]);
                if(!result)result=::posix_spawnp(&pid_,argv[0],&actions,nullptr,argv.data(),::environ);
                ::posix_spawn_file_actions_destroy(&actions);
            }
            ::close(pipe[1]);
            if(result) {
                ::close(pipe[0]);pid_=-1;
                throw std::runtime_error(result==ENOENT?"File selection requires zenity on PATH":
                    "Could not open system picker: "+std::string(std::strerror(result)));
            }
            output_=pipe[0];selection_.clear();
        }
    public:
        std::optional<std::filesystem::path> poll() {
            if(!active())return {};
            int status=0;
            const auto result=::waitpid(pid_,&status,WNOHANG);
            if(result<0&&errno==EINTR)return {};
            if(result<0) {
                pid_=-1;closeOutput();
                throw std::runtime_error("Could not wait for the system picker");
            }
            if(result>0)pid_=-1;
            char buffer[4096];
            for(;;) {
                const auto count=::read(output_,buffer,sizeof(buffer));
                if(count>0) {
                    selection_.append(buffer,static_cast<std::size_t>(count));
                    if(selection_.size()>4096) {stop();throw std::runtime_error("Selected path is too long");}
                } else if(count<0&&errno==EINTR)continue;
                else if(count<0&&errno!=EAGAIN&&errno!=EWOULDBLOCK) {
                    stop();throw std::runtime_error("Could not read the selection");
                } else break;
            }
            if(result==0)return {};
            closeOutput();
            if(WIFEXITED(status)&&WEXITSTATUS(status)==1)return {}; // Cancel.
            if(!WIFEXITED(status)||WEXITSTATUS(status)!=0)throw std::runtime_error("The system picker failed");
            if(!selection_.empty()&&selection_.back()=='\n')selection_.pop_back();
            if(selection_.empty())return {};
            return std::filesystem::path(selection_).lexically_normal();
        }
    };
}
